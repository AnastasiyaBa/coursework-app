"""
fuzzy_mf_builder.py
Модуль для автоматического построения функций принадлежности (ФП)
на основе эмпирических данных.
Автор: Баринова Анастасия, ПИ 31/2
"""

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Union, Optional


def _preprocess_data(data: np.ndarray, filter_outliers: bool = True) -> np.ndarray:
    """
    Очищает входные данные: преобразует в массив NumPy, удаляет NaN/Inf,
    при необходимости фильтрует выбросы по правилу 1.5*IQR.

    Параметры:
    ----------
    data : array-like
        Исходные данные.
    filter_outliers : bool, optional
        Флаг фильтрации выбросов (по умолчанию True).

    Возвращает:
    ----------
    np.ndarray
        Очищенный одномерный массив данных.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]  # Удаляем NaN и Inf

    if filter_outliers and len(data) > 4:
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        data = data[(data >= lower_bound) & (data <= upper_bound)]

    return data


def _split_into_clusters(data: np.ndarray, n_terms: int) -> List[np.ndarray]:
    """
    Разбивает отсортированный массив данных на n_terms кластеров
    с помощью квантилей.

    Параметры:
    ----------
    data : np.ndarray
        Отсортированный одномерный массив данных.
    n_terms : int
        Количество кластеров (термов).

    Возвращает:
    ----------
    List[np.ndarray]
        Список кластеров (массивов).
    """
    if n_terms <= 1:
        return [data]

    clusters = []
    percentiles = np.linspace(0, 100, n_terms + 1)
    boundaries = np.percentile(data, percentiles)

    for i in range(n_terms):
        lower = boundaries[i]
        upper = boundaries[i + 1]
        if i == 0:
            cluster = data[data <= upper]
        elif i == n_terms - 1:
            cluster = data[data >= lower]
        else:
            cluster = data[(data >= lower) & (data < upper)]
        clusters.append(cluster)

    return clusters


def _calculate_cluster_stats(cluster: np.ndarray) -> Dict[str, float]:
    """
    Вычисляет статистики для одного кластера данных.

    Параметры:
    ----------
    cluster : np.ndarray
        Одномерный массив данных кластера.

    Возвращает:
    ----------
    Dict[str, float]
        Словарь со статистиками: min, max, q1, median, q3,
        mean, std, iqr, range.
    """
    if len(cluster) == 0:
        return {
            "min": 0,
            "max": 0,
            "q1": 0,
            "median": 0,
            "q3": 0,
            "mean": 0,
            "std": 0,
            "iqr": 0,
            "range": 0,
        }

    stats_dict = {
        "min": np.min(cluster),
        "max": np.max(cluster),
        "q1": np.percentile(cluster, 25),
        "median": np.median(cluster),
        "q3": np.percentile(cluster, 75),
        "mean": np.mean(cluster),
        "std": np.std(cluster) if len(cluster) > 1 else 0,
        "iqr": np.percentile(cluster, 75) - np.percentile(cluster, 25),
        "range": np.max(cluster) - np.min(cluster),
    }

    return stats_dict


def _select_mf_type(
    stats: Dict[str, float], alpha: float = 0.3, gamma: float = 0.1
) -> str:
    """
    На основе статистик кластера выбирает тип ФП.

    Параметры:
    ----------
    stats : Dict[str, float]
        Словарь со статистиками кластера.
    alpha : float, optional
        Порог для выбора трапециевидной ФП (IQR/range > alpha).
    gamma : float, optional
        Порог симметрии для выбора гауссовой ФП (|mean-med|/std < gamma).

    Возвращает:
    ----------
    str
        Тип ФП: 'triangular', 'trapezoidal' или 'gaussian'.
    """
    if stats["range"] == 0:
        return "triangular"

    # Критерий для трапециевидной ФП
    iqr_ratio = stats["iqr"] / stats["range"] if stats["range"] > 0 else 0
    if iqr_ratio > alpha and stats["iqr"] > 0:
        return "trapezoidal"

    # Критерий для гауссовой ФП
    if stats["std"] > 0:
        symmetry_ratio = abs(stats["mean"] - stats["median"]) / stats["std"]
        if symmetry_ratio < gamma:
            return "gaussian"

    # По умолчанию - треугольная
    return "triangular"


def _calculate_mf_params(
    mf_type: str, stats: Dict[str, float], epsilon: float = 0.1
) -> Tuple:
    """
    По типу ФП и статистикам кластера вычисляет кортеж параметров.

    Параметры:
    ----------
    mf_type : str
        Тип ФП: 'triangular', 'trapezoidal' или 'gaussian'.
    stats : Dict[str, float]
        Словарь со статистиками кластера.
    epsilon : float, optional
        Коэффициент запаса для расширения носителя ФП.

    Возвращает:
    ----------
    Tuple
        Кортеж параметров ФП.
    """
    iqr = stats["iqr"]
    min_val = stats["min"]
    max_val = stats["max"]

    if mf_type == "triangular":
        a = min_val - epsilon * iqr
        m = stats["median"]
        b = max_val + epsilon * iqr
        return (a, m, b)

    elif mf_type == "trapezoidal":
        a = min_val - epsilon * iqr
        m1 = stats["q1"]
        m2 = stats["q3"]
        b = max_val + epsilon * iqr
        return (a, m1, m2, b)

    elif mf_type == "gaussian":
        c = stats["mean"]
        # Для нормального распределения IQR ≈ 1.349σ
        sigma = iqr / 1.349 if iqr > 0 else (max_val - min_val) / 6
        return (c, sigma)

    else:
        raise ValueError(f"Неизвестный тип ФП: {mf_type}")


def build_membership_functions(
    data: Union[List[float], np.ndarray],
    n_terms: int,
    term_names: Optional[List[str]] = None,
    filter_outliers: bool = True,
    alpha: float = 0.3,
    gamma: float = 0.1,
    epsilon: float = 0.1,
) -> List[Dict]:
    """
    Автоматически строит функции принадлежности для лингвистической переменной.

    Параметры:
    ----------
    data : array-like
        Одномерный массив числовых данных.
    n_terms : int
        Количество лингвистических термов (кластеров) для построения.
    term_names : list of str, optional
        Список имен для термов. Длина должна быть равна n_terms.
        Если не указан, генерируются имена 'term_1', 'term_2', ...
    filter_outliers : bool, optional
        Флаг фильтрации выбросов по правилу 1.5*IQR (по умолчанию True).
    alpha : float, optional
        Порог для выбора трапециевидной ФП (IQR/range > alpha).
    gamma : float, optional
        Порог симметрии для выбора гауссовой ФП (|mean-med|/std < gamma).
    epsilon : float, optional
        Коэффициент запаса для расширения носителя ФП.

    Возвращает:
    ----------
    list of dict
        Список словарей. Каждый словарь содержит:
        - 'term_name' : str, имя терма.
        - 'mf_type' : str, тип ФП ('triangular', 'trapezoidal', 'gaussian').
        - 'params' : tuple, параметры ФП.
        - 'stats' : dict, статистики кластера.
    """
    # 1. Предобработка данных
    clean_data = _preprocess_data(data, filter_outliers)

    if len(clean_data) < n_terms:
        raise ValueError(
            f"Недостаточно данных после очистки: {len(clean_data)} < {n_terms}"
        )

    # 2. Сортировка и разбиение на кластеры
    sorted_data = np.sort(clean_data)
    clusters = _split_into_clusters(sorted_data, n_terms)

    # 3. Генерация имён термов, если не заданы
    if term_names is None:
        term_names = [f"term_{i+1}" for i in range(n_terms)]
    elif len(term_names) != n_terms:
        raise ValueError(
            f"Длина term_names ({len(term_names)}) должна равняться n_terms ({n_terms})"
        )

    # 4. Обработка каждого кластера
    results = []
    for i, (cluster, term_name) in enumerate(zip(clusters, term_names)):
        if len(cluster) == 0:
            continue

        # Вычисление статистик
        stats = _calculate_cluster_stats(cluster)

        # Выбор типа ФП
        mf_type = _select_mf_type(stats, alpha, gamma)

        # Расчёт параметров
        params = _calculate_mf_params(mf_type, stats, epsilon)

        # Формирование результата
        result = {
            "term_name": term_name,
            "mf_type": mf_type,
            "params": params,
            "stats": stats,
        }
        results.append(result)

    return results


def visualize_mfs(
    results: List[Dict],
    data: Union[List[float], np.ndarray],
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    """
    Строит совмещённый график: гистограмма исходных данных и
    графики построенных функций принадлежности.

    Параметры:
    ----------
    results : list of dict
        Результат работы функции build_membership_functions.
    data : array-like
        Исходные данные (до предобработки).
    figsize : tuple, optional
        Размер графика (ширина, высота).
    """
    data = np.asarray(data)
    data = data[np.isfinite(data)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

    # 1. Гистограмма данных
    ax1.hist(data, bins=30, density=True, alpha=0.7, color="skyblue", edgecolor="black")
    ax1.set_title("Гистограмма исходных данных")
    ax1.set_xlabel("Значение")
    ax1.set_ylabel("Плотность")
    ax1.grid(True, alpha=0.3)

    # 2. Графики функций принадлежности
    ax2.set_title("Построенные функции принадлежности")
    ax2.set_xlabel("Значение")
    ax2.set_ylabel("Степень принадлежности")
    ax2.grid(True, alpha=0.3)

    # Определяем общий диапазон для графика
    x_min = min([res["stats"]["min"] for res in results]) - 1
    x_max = max([res["stats"]["max"] for res in results]) + 1
    x = np.linspace(x_min, x_max, 500)

    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))

    for i, res in enumerate(results):
        term_name = res["term_name"]
        mf_type = res["mf_type"]
        params = res["params"]

        # Вычисляем значения ФП для всех x
        if mf_type == "triangular":
            a, m, b = params
            y = np.maximum(0, np.minimum((x - a) / (m - a), (b - x) / (b - m)))
        elif mf_type == "trapezoidal":
            a, m1, m2, b = params
            y = np.maximum(
                0, np.minimum(np.minimum((x - a) / (m1 - a), 1), (b - x) / (b - m2))
            )
        elif mf_type == "gaussian":
            c, sigma = params
            y = np.exp(-((x - c) ** 2) / (2 * sigma**2))
        else:
            y = np.zeros_like(x)

        ax2.plot(x, y, label=f"{term_name} ({mf_type})", color=colors[i], linewidth=2)
        # Показываем важные точки
        if mf_type == "triangular":
            ax2.plot(params, [0, 1, 0], "o", color=colors[i], markersize=6)
        elif mf_type == "trapezoidal":
            ax2.plot(
                [params[0], params[1], params[2], params[3]],
                [0, 1, 1, 0],
                "o",
                color=colors[i],
                markersize=6,
            )
        elif mf_type == "gaussian":
            ax2.plot(params[0], 1, "o", color=colors[i], markersize=6)

    ax2.legend(loc="best")
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.show()


def export_to_skfuzzy(results: List[Dict], variable_name: str) -> str:
    """
    Генерирует код для создания нечёткой переменной в библиотеке scikit-fuzzy.

    Параметры:
    ----------
    results : list of dict
        Результат работы build_membership_functions.
    variable_name : str
        Имя переменной для scikit-fuzzy.

    Возвращает:
    ----------
    str
        Строка с кодом Python.
    """
    code_lines = []
    code_lines.append(f"# Создание переменной {variable_name}")
    code_lines.append(
        f"{variable_name} = ctrl.Antecedent(np.arange(0, 100, 1), '{variable_name}')"
    )
    code_lines.append("")

    for res in results:
        term_name = res["term_name"]
        mf_type = res["mf_type"]
        params = res["params"]

        if mf_type == "triangular":
            a, m, b = params
            code_lines.append(
                f"{variable_name}['{term_name}'] = fuzz.trimf({variable_name}.universe, [{a:.2f}, {m:.2f}, {b:.2f}])"
            )
        elif mf_type == "trapezoidal":
            a, m1, m2, b = params
            code_lines.append(
                f"{variable_name}['{term_name}'] = fuzz.trapmf({variable_name}.universe, [{a:.2f}, {m1:.2f}, {m2:.2f}, {b:.2f}])"
            )
        elif mf_type == "gaussian":
            c, sigma = params
            code_lines.append(
                f"{variable_name}['{term_name}'] = fuzz.gaussmf({variable_name}.universe, {c:.2f}, {sigma:.2f})"
            )

    return "\n".join(code_lines)


# Пример использования модуля (демонстрация)
if __name__ == "__main__":
    print("Демонстрация работы модуля fuzzy_mf_builder")
    print("=" * 50)

    # 1. Создаём синтетические данные
    np.random.seed(42)
    data = np.concatenate(
        [
            np.random.normal(20, 5, 200),
            np.random.normal(50, 7, 300),
            np.random.normal(80, 6, 150),
        ]
    )

    # 2. Строим функции принадлежности
    results = build_membership_functions(
        data=data,
        n_terms=3,
        term_names=["Низкий", "Средний", "Высокий"],
        filter_outliers=True,
    )

    # 3. Выводим результаты
    print("Построенные функции принадлежности:")
    for res in results:
        print(f"  {res['term_name']}: {res['mf_type']} {res['params']}")

    # 4. Визуализируем
    visualize_mfs(results, data)

    # 5. Экспортируем код для scikit-fuzzy
    print("\nКод для scikit-fuzzy:")
    print(export_to_skfuzzy(results, "my_variable"))
