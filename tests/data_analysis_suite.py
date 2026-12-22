"""运筹学实验一的单题自测与报告评分。"""

import ast
import inspect
import textwrap

import numpy as np
import pandas as pd

from base_test_suite import BaseTestSuite


class DataAnalysisSuite(BaseTestSuite):
    exercises = (
        "create_and_add_arrays", "get_stocks_price", "compute_scores", "process_exam_results",
        "select_large_discount_orders", "clean_customer_records",
        "build_stock_sales_detail", "summarize_customer_orders",
    )

    def calculate_grade(self, passed_tests, total_tests):
        # 八题等权，每题 12.5 分，缺失的题目也计入分母。
        return self.maximum_grade * passed_tests / len(self.exercises)

    def __init__(self):
        super().__init__()
        # 缺少评分标记或函数时，该题仍计入满分。
        self.test_results = dict.fromkeys(self.exercises, 0)

    def check(self, target):
        name = target.__name__
        if name not in self.exercises:
            raise ValueError("请核对习题函数名。")
        self.test_results[name] = 0
        try:
            self._check_vectorization(target)
            getattr(self, f"test_{name}")(target)
        except Exception as error:
            self._print_test_failure(name, error)
        else:
            self.test_results[name] = 1
            self._print_test_success(name)

    def _check_vectorization(self, target):
        try:
            source = inspect.getsource(target)
        except (OSError, TypeError):
            source = self.function_source_codes.get(target.__name__)
        if not source:
            return
        tree = ast.parse(textwrap.dedent(source))
        loops = (ast.For, ast.AsyncFor, ast.While, ast.comprehension)
        if any(isinstance(node, loops) for node in ast.walk(tree)):
            raise AssertionError("请使用数组或整列运算，避免逐项循环或推导式。")

        required = {
            "create_and_add_arrays": ("arange", "ones_like", "zeros_like"),
            "process_exam_results": ("where",),
        }
        calls = {node.func.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        for method in required.get(target.__name__, ()):
            if method not in calls:
                raise AssertionError(f"请使用 np.{method}()。")
        if target.__name__ == "process_exam_results":
            if any(isinstance(node, (ast.If, ast.IfExp)) for node in ast.walk(tree)):
                raise AssertionError("请用 np.where 逐项选择，避免 if/else。")

    def run_all_tests(self):
        for name in self.exercises:
            target = self.test_targets.get(f"test_{name}")
            if target is None:
                self._print_test_failure(name, "未找到函数，请检查评分标记和函数名。")
            else:
                self.check(target)

    @staticmethod
    def _arrays(result, count, shape=None):
        assert isinstance(result, tuple) and len(result) == count, f"请按顺序返回 {count} 个数组。"
        for item in result:
            assert isinstance(item, np.ndarray), "请返回 NumPy 数组。"
            if shape is not None:
                assert item.shape == shape, f"数组形状应为 {shape}。"
        return result

    def test_create_and_add_arrays(self, target):
        for n in (1, 4, 6):
            a, b, c, d = self._arrays(target(n), 4, (n,))
            np.testing.assert_array_equal(a, np.arange(n), err_msg="请检查 A 的起止位置。")
            np.testing.assert_array_equal(b, np.full(n, n), err_msg="B 的每个元素应等于 n。")
            np.testing.assert_array_equal(c, np.zeros(n), err_msg="C 应为全零数组。")
            np.testing.assert_array_equal(d, np.arange(n) + n, err_msg="请检查三个数组之和。")

    def test_get_stocks_price(self, target):
        for days, stocks, rows in [(1, 5, [0]), (4, 1, [0, 3]), (8, 3, [0, 3, 6])]:
            prices = np.arange(days * stocks).reshape(days, stocks) + 10
            result = target(prices.copy())
            assert isinstance(result, np.ndarray) and result.ndim == 2, "请保留二维结构。"
            np.testing.assert_array_equal(result, prices[rows], err_msg="请核对起始行和步长。")

    def test_compute_scores(self, target):
        scores = np.array([[80, 90, 85], [70, 60, 65], [90, 80, 85], [85, 75, 80], [60, 70, 75]])
        for data, means, totals in [
            (scores, [77, 75, 78], [255, 195, 255, 240, 205]),
            (np.array([[100]]), [100], [100]),
            (np.array([[10, 20], [11, 24]]), [10.5, 22], [30, 35]),
        ]:
            mean, total = self._arrays(target(data), 2)
            assert mean.shape == (len(means),) and total.shape == (len(totals),), "请检查聚合方向。"
            np.testing.assert_allclose(mean, means, err_msg="请检查各科均分。")
            np.testing.assert_allclose(total, totals, err_msg="请检查每名学生的总分。")

    def test_process_exam_results(self, target):
        for values, threshold, letters, bonus in [
            ([90, 89, 80, 79, 70, 69, 60, 59], 60, "ABBCCDDF", [95, 89, 80, 79, 70, 69, 60, 59]),
            ([100, 75, 65, 55], 70, "ACDF", [105, 75, 65, 55]),
        ]:
            scores = np.array(values)
            result = target(scores.copy()) if threshold == 60 else target(scores.copy(), pass_threshold=threshold)
            passed, grades, adjusted = self._arrays(result, 3, scores.shape)
            assert passed.dtype.kind == "b", "及格标记应为布尔数组。"
            np.testing.assert_array_equal(passed, scores >= threshold, err_msg="请核对及格线。")
            np.testing.assert_array_equal(grades, list(letters), err_msg="请检查各等级的边界。")
            np.testing.assert_array_equal(adjusted, bonus, err_msg="请核对加分条件。")

    def test_select_large_discount_orders(self, target):
        orders = pd.DataFrame({
            "order_id": ["O4", "O2", "O3", "O1", "O5"],
            "order_date": ["2026-03-02", "2026-03-01", "2026-03-03", "2026-03-04", "2026-03-05"],
            "customer_id": ["C2", "C1", "C3", "C1", "C4"],
            "product_id": ["P2", "P1", "P3", "P4", "P5"],
            "quantity": [5, 5, 3, 2, 4],
            "discount": [0.15, 0.15, 0.20, 0.25, None],
        })
        original = orders.copy(deep=True)
        result = target(orders, min_quantity=3, min_discount=0.15)
        assert isinstance(result, pd.DataFrame), "请返回处理后的 DataFrame。"
        expected = pd.DataFrame(
            {
                "order_date": ["2026-03-01", "2026-03-02", "2026-03-03"],
                "customer_id": ["C1", "C2", "C3"],
                "product_id": ["P1", "P2", "P3"],
                "quantity": [5, 5, 3],
                "discount": [0.15, 0.15, 0.20],
            },
            index=pd.Index(["O2", "O4", "O3"], name="order_id"),
        )
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(orders, original)

    def test_clean_customer_records(self, target):
        customers = pd.DataFrame({
            "customer_id": ["C2", "C1", "C2", "C3"],
            "customer_name": ["Bob Li", "Alice Zhang", "Bob Revised", "Chen Wu"],
            "city": ["Beijing", "Shanghai", "Shenzhen", None],
            "segment": ["teacher", "student", "corporate", "student"],
            "email": ["old@example.com", None, "new@example.com", None],
        })
        original = customers.copy(deep=True)
        result = target(customers)
        assert isinstance(result, pd.DataFrame), "请返回处理后的 DataFrame。"
        expected = pd.DataFrame({
            "customer_id": ["C3", "C2", "C1"],
            "customer_name": ["Chen Wu", "Bob Li", "Alice Zhang"],
            "city": [None, "Beijing", "Shanghai"],
            "segment": pd.Series(["student", "teacher", "student"], dtype="string"),
            "email": ["unknown", "old@example.com", "unknown"],
        })
        pd.testing.assert_frame_equal(result, expected, check_dtype=True)
        pd.testing.assert_frame_equal(customers, original)

    def test_build_stock_sales_detail(self, target):
        inventory = pd.DataFrame({
            "product_id": ["P1", "P2", "P3"],
            "warehouse": ["Shanghai", "Shanghai", "Shanghai"],
            "stock": [7, 8, 5],
        })
        monthly_sales = pd.DataFrame({
            "product_id": ["P1", "P3", "P4"],
            "2026-02": [90, 70, 30],
            "2026-03": [100, 75, 40],
        })
        originals = [inventory.copy(deep=True), monthly_sales.copy(deep=True)]
        result = target(inventory, monthly_sales)
        assert isinstance(result, pd.DataFrame), "请返回处理后的 DataFrame。"
        expected = pd.DataFrame({
            "product_id": ["P3", "P1"],
            "warehouse": ["Shanghai", "Shanghai"],
            "stock": [5, 7],
            "2026-03": [75, 100],
            "sales_per_stock": [15.0, 14.29],
        })
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(inventory, originals[0])
        pd.testing.assert_frame_equal(monthly_sales, originals[1])

        for left, right in [(inventory.iloc[[0, 0, 1]], monthly_sales),
                            (inventory, monthly_sales.iloc[[0, 0, 1]])]:
            try:
                target(left, right)
            except pd.errors.MergeError:
                continue
            raise AssertionError("两表都要检查重复键，请设置 validate='one_to_one'。")

    def test_summarize_customer_orders(self, target):
        orders = pd.DataFrame({
            "order_id": ["O1", "O1", "O2", "O3", "O4"],
            "customer_id": ["C2", "C2", "C2", "C3", "C1"],
            "product_id": ["P1", "P2", "P2", "P1", "P3"],
            "quantity": [2, 1, 3, 4, 1],
            "discount": [0.0, 0.1, 0.1, 0.15, 0.05],
        })
        original = orders.copy(deep=True)
        result = target(orders)
        assert isinstance(result, pd.DataFrame), "请返回处理后的 DataFrame。"
        expected = pd.DataFrame({
            "customer_id": ["C2", "C3", "C1"],
            "order_count": [2, 1, 1],
            "product_count": [2, 1, 1],
            "total_quantity": [6, 4, 1],
            "average_discount": [0.067, 0.15, 0.05],
        })
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(orders, original)
