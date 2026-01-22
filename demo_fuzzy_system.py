"""
demo_fuzzy_system.py
Демонстрация интеграции модуля fuzzy_mf_builder в нечёткую продукционную систему.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from fuzzy_mf_builder import build_membership_functions, visualize_mfs


def main():
    print("ДЕМОНСТРАЦИОННАЯ НЕЧЁТКАЯ СИСТЕМА")
    print("=" * 50)

    # 1. Генерация исторических данных
    np.random.seed(123)
    n_samples = 200

    # Данные о выполненных заданиях (0-15)
    historical_tasks = np.random.randint(0, 16, size=n_samples)

    # Данные о среднем балле (2.0-5.0)
    historical_scores = np.random.uniform(2.0, 5.0, size=n_samples)

    # 2. Автоматическое построение ФП для входных переменных
    print("\n1. Автоматическое построение ФП для переменной 'tasks_completed':")
    tasks_results = build_membership_functions(
        data=historical_tasks,
        n_terms=3,
        term_names=["Мало", "Умеренно", "Много"],
        filter_outliers=True,
    )

    for res in tasks_results:
        print(f"   {res['term_name']}: {res['mf_type']} {res['params']}")

    print("\n2. Автоматическое построение ФП для переменной 'average_score':")
    score_results = build_membership_functions(
        data=historical_scores,
        n_terms=3,
        term_names=["Низкий", "Средний", "Высокий"],
        filter_outliers=True,
    )

    for res in score_results:
        print(f"   {res['term_name']}: {res['mf_type']} {res['params']}")

    # 3. Создание нечётких переменных в scikit-fuzzy
    # Входные переменные
    tasks = ctrl.Antecedent(np.arange(0, 16, 1), "tasks_completed")
    score = ctrl.Antecedent(np.arange(2.0, 5.1, 0.1), "average_score")

    # Выходная переменная (уровень загрузки 0-10)
    workload = ctrl.Consequent(np.arange(0, 11, 1), "workload_level")

    # 4. Назначение автоматически построенных ФП входным переменным
    def assign_mf_to_antecedent(antecedent, results):
        """Назначает ФП из results переменной antecedent."""
        for res in results:
            params = res["params"]
            if res["mf_type"] == "triangular":
                a, m, b = params
                antecedent[res["term_name"]] = fuzz.trimf(
                    antecedent.universe, [a, m, b]
                )
            elif res["mf_type"] == "trapezoidal":
                a, m1, m2, b = params
                antecedent[res["term_name"]] = fuzz.trapmf(
                    antecedent.universe, [a, m1, m2, b]
                )
            elif res["mf_type"] == "gaussian":
                c, sigma = params
                antecedent[res["term_name"]] = fuzz.gaussmf(
                    antecedent.universe, c, sigma
                )

    assign_mf_to_antecedent(tasks, tasks_results)
    assign_mf_to_antecedent(score, score_results)

    # 5. Ручное задание ФП для выходной переменной (для простоты)
    workload["Низкий"] = fuzz.trimf(workload.universe, [0, 0, 4])
    workload["Средний"] = fuzz.trimf(workload.universe, [2, 5, 8])
    workload["Высокий"] = fuzz.trimf(workload.universe, [6, 10, 10])

    # 6. Создание базы нечётких правил
    rule1 = ctrl.Rule(tasks["Мало"] & score["Низкий"], workload["Низкий"])
    rule2 = ctrl.Rule(tasks["Умеренно"] & score["Средний"], workload["Средний"])
    rule3 = ctrl.Rule(tasks["Много"] & score["Высокий"], workload["Высокий"])
    rule4 = ctrl.Rule(tasks["Много"] & score["Средний"], workload["Высокий"])
    rule5 = ctrl.Rule(tasks["Умеренно"] & score["Высокий"], workload["Средний"])
    rule6 = ctrl.Rule(tasks["Мало"] & score["Высокий"], workload["Низкий"])

    # 7. Создание и активация системы управления
    workload_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6])
    workload_sim = ctrl.ControlSystemSimulation(workload_ctrl)

    # 8. Тестирование системы на нескольких примерах
    test_cases = [
        (3, 3.5),  # Мало заданий, низкий балл
        (8, 4.0),  # Умеренно заданий, средний балл
        (12, 4.8),  # Много заданий, высокий балл
        (10, 4.2),  # Промежуточный случай
    ]

    print("\n3. Тестирование нечёткой системы:")
    print("-" * 40)

    for tasks_val, score_val in test_cases:
        workload_sim.input["tasks_completed"] = tasks_val
        workload_sim.input["average_score"] = score_val

        try:
            workload_sim.compute()
            output = workload_sim.output["workload_level"]

            # Определение лингвистического значения
            if output <= 3.5:
                linguistic = "Низкий"
            elif output <= 6.5:
                linguistic = "Средний"
            else:
                linguistic = "Высокий"

            print(
                f"  Заданий: {tasks_val:2d}, Балл: {score_val:.1f} -> "
                f"Загрузка: {output:.2f} ({linguistic})"
            )
        except Exception as e:
            print(f"  Ошибка для ({tasks_val}, {score_val}): {e}")

    # 9. Визуализация работы системы для последнего тестового случая
    print("\n4. Визуализация последнего тестового случая...")
    workload_sim.input["tasks_completed"] = 10
    workload_sim.input["average_score"] = 4.2
    workload_sim.compute()

    # Визуализация
    tasks.view(sim=workload_sim)
    score.view(sim=workload_sim)
    workload.view(sim=workload_sim)

    print("\nДемонстрация завершена успешно!")


if __name__ == "__main__":
    main()
