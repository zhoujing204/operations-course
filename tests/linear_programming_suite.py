from pathlib import Path

import numpy as np
import pandas as pd

from base_test_suite import BaseTestSuite
from termcolor import colored

DATA_DIR = Path(__file__).resolve().parents[1] / "实验02-线性规划" / "data"


class LinearProgrammingSuite(BaseTestSuite):
    """实验二：线性规划与整数线性规划的合并测试套件"""

    # 六个测试中通过三个记100分，全部通过记200分。
    required_tests_for_100_points = 3
    maximum_grade = 200

    def test_solve_machine_production_lp(self, target):
        """测试习题1"""
        test_name = "test_solve_machine_production_lp"
        self.test_results[test_name] = 0
        self.test_targets[test_name] = target

        try:
            # 调用目标函数并检查返回结果
            result = target(DATA_DIR / "machines.csv")

            # 检查返回的结果是否包含所有必需的键
            expected_keys = {"status", "甲机床生产数量", "乙机床生产数量", "总利润"}
            assert expected_keys.issubset(result.keys()), f"返回结果应包含键：{expected_keys}"

            # 检查最优解状态：状态应为 Optimal
            assert result["status"] == "Optimal", "期望的状态应为 Optimal"

            # 检查最优生产数量和总利润（允许细微浮点误差）
            assert abs(result["甲机床生产数量"] - 2) < 1e-6, "甲机床生产数量计算错误"
            assert abs(result["乙机床生产数量"] - 6) < 1e-6, "乙机床生产数量计算错误"
            assert abs(result["总利润"] - 26000) < 1e-6, "总利润计算错误"

            self.test_results[test_name] = 1
            print(colored(f"恭喜你通过了习题1 {test_name} 测试。{sum(self.test_results.values())}/{len(self.test_results)}", "green"))

        except NotImplementedError as error:
            print(error)
        except Exception as e:
            print(colored(f"测试失败 {test_name}: {str(e)}", "red"))

    def test_formulate_lp_problem(self, target):
        """测试习题2"""
        test_name = "test_formulate_lp_problem"
        self.test_results[test_name] = 0
        self.test_targets[test_name] = target

        try:
            c = np.ones(3)
            A = np.array([[2, 1, 2], [1, 0, 0], [0, 1, 0], [0, 0, -1]])
            b = np.array([5, 7, 9, 4])
            feasible, bounded, solution = target(*A.shape, c, A, b)
            assert feasible and bounded, "该问题可行且有有限最优值"
            np.testing.assert_allclose(solution, [2, 9, -4], atol=1e-4, err_msg="请核对自由变量的边界")

            self.test_results[test_name] = 1
            print(colored(f"恭喜你通过了习题2 {test_name} 测试。{sum(self.test_results.values())}/{len(self.test_results)}", "green"))

        except NotImplementedError as error:
            print(error)
        except Exception as e:
            print(colored(f"测试失败 {test_name}: {str(e)}", "red"))

    def test_solve_investment_problem(self, target):
        """测试习题3"""
        test_name = "test_solve_investment_problem"
        self.test_results[test_name] = 0
        self.test_targets[test_name] = target

        try:
            result = target(pd.read_csv(DATA_DIR / "stocks.csv"))
            assert result["status"] == "Optimal", "期望的状态应为 Optimal"
            assert abs(result["profit"] - 1098.60) <= 0.1, "目标函数计算错误"
            assert abs(result["x1"] - 33.83) <= 0.1, "x1 计算错误"
            assert abs(result["x2"] - 0.0) <= 0.1, "x2 计算错误"
            assert abs(result["x3"] - 0.0) <= 0.1, "x3 计算错误"
            assert abs(result["x4"] - 104.45) <= 0.1, "x4 计算错误"
            assert abs(result["x5"] - 32.05) <= 0.1, "x5 计算错误"
            assert abs(result["x6"] - 0.0) <= 0.1, "x6 计算错误"

            self.test_results[test_name] = 1
            print(colored(f"恭喜你通过了习题3 {test_name} 测试。{sum(self.test_results.values())}/{len(self.test_results)}", "green"))

        except NotImplementedError as error:
            print(error)
        except Exception as e:
            print(colored(f"测试失败 {test_name}: {str(e)}", "red"))

    # 整数线性规划习题

    def test_plan_invite_list(self, target):
        """测试习题6：派对邀请名单规划问题"""
        test_name = "test_plan_invite_list"
        self.test_results[test_name] = 0
        self.test_targets[test_name] = target

        def check_invitation(n, m, teams, conflicts, scores, expected):
            scores = np.asarray(scores, dtype=float)
            status, result, objective = target(n, m, teams, conflicts, scores)
            assert status == 1, "应找到最优解"
            chosen = np.asarray(result)
            assert chosen.shape == (n,) and np.isin(chosen, [0, 1]).all(), "请返回每个人的二元决策"
            assert chosen.sum() >= m, "邀请人数不足"
            assert all(chosen[t].sum() >= len(t) / 4 for t in teams), "团队覆盖不足"
            assert all(chosen[g].sum() <= 1 for g in conflicts), "违反冲突约束"
            # 同一目标值可能对应多份名单，逐项核对可行性和实际分数。
            assert abs(scores @ chosen - expected) < 1e-6, "名单的总分未达到最优"
            assert abs(objective - expected) < 1e-6, "目标值计算错误"

        def inner_test_case_1():
            n = 20
            m = 12
            T_lists = [[1, 5, 12, 18, 19], [2, 3, 4, 6, 7],
                       [1, 2, 4, 7, 8, 9, 10, 11, 12, 14, 16],
                       [1, 3, 4, 5, 6, 13, 15, 17, 18, 19],
                       [1, 5, 7, 8, 9, 19]]
            G_lists = [[1, 5], [5, 19], [4, 7], [4, 12], [4, 19],
                       [4, 18], [3, 4, 15, 19], [4, 7, 18, 2]]
            pp_scores = [1, 2, 2, 1, 4, 5, 1, 2, 3, 4, 5, 1, 2,
                        3.5, 1, 0.6, 0, 1, 8, 8]

            check_invitation(n, m, T_lists, G_lists, pp_scores, 18.1)

        # 测试用例2
        def inner_test_case_2():
            from random import Random
            randint = Random(1).randint
            n = 16
            m = 8
            num_teams = 4
            num_grievances = 3
            T_lists = [list(set([randint(0, n-1) for k in range(randint(3,10))]))
                      for i in range(num_teams)]
            G_lists = [list(set([randint(0, n-1) for k in range(randint(2,4))]))
                      for i in range(num_grievances)]
            pp_scores = [randint(0, 8) for i in range(n)]

            check_invitation(n, m, T_lists, G_lists, pp_scores, 29)

        # 执行测试用例
        try:
            inner_test_case_1()
            inner_test_case_2()
            self.test_results[test_name] = 1
            print(colored(f"习题6通过 {test_name} 测试。{sum(self.test_results.values())}/{len(self.test_results)}", "green"))

        except NotImplementedError as error:
            print(error)
        except Exception as e:
            print(colored(f"测试失败 {test_name}: {str(e)}", "red"))

    def test_encode_and_solve_three_coloring(self, target):
        """测试习题7：三色图着色问题"""
        test_name = "test_encode_and_solve_three_coloring"
        self.test_results[test_name] = 0
        self.test_targets[test_name] = target

        def check_three_color_assign(n, edge_list, color_assign):
            assert len(color_assign) == n, f'Error: 你的颜色分配列表的长度为{len(color_assign)}, 应该等于节点数{n}'
            assert (all( col == 'r' or col == 'b' or col == 'g' for col in color_assign)),\
                   f'错误: 颜色分配列表中的值应该为r, g, 或者b. 你的代码返回的是{color_assign}'
            for (i, j) in edge_list:
                ci = color_assign[i]
                cj = color_assign[j]
                assert ci != cj, f' 错误: 边 ({i,j}) 有相同的颜色 ({ci, cj})'

        try:
            # 测试用例1
            n = 5
            edge_list = [(1,2), (1, 3), (1,4), (2, 4), (3,4)]
            # 调用目标函数并检查返回结果
            (flag, color_assign) = target(n, np.array(edge_list))
            assert flag == True, "错误： 这个图可以用三种颜色覆盖, 应该返回True"
            check_three_color_assign(n, edge_list, color_assign)

            # 测试用例2
            n = 5
            edge_list = [(1,2), (1, 3), (1,4), (2,3), (2, 4), (3,4)]
            (flag, color_assign) = target(n, np.array(edge_list))
            assert flag == False, "错误： 这个图不能用三种颜色覆盖, 应该返回False"

            # 测试用例3
            n = 10
            edge_list = [ (1, 5), (1, 7), (1, 9), (2, 4), (2, 5), (2, 9), (3, 4), (3, 6), (3,7), (3,8), (4, 5), (4,6), (4,7), (4,9),(5,6), (5,7),(6,8),(7,9),(8,9)]
            (flag, color_assign) = target(n, np.array(edge_list))
            assert flag == True, "错误： 这个图可以用三种颜色覆盖, 应该返回True"
            check_three_color_assign(n, edge_list, color_assign)

            self.test_results[test_name] = 1
            print(colored(f"习题7通过 {test_name} 测试。{sum(self.test_results.values())}/{len(self.test_results)}", "green"))


        except NotImplementedError as error:
            print(error)
        except Exception as e:
            print(colored(f"测试失败 {test_name}: {str(e)}", "red"))


    def test_solve_worker_assignment_lp(self, target):
        """测试习题5：工人指派问题"""
        test_name = "test_solve_worker_assignment_lp"
        self.test_results[test_name] = 0
        self.test_targets[test_name] = target

        try:
            # 调用目标函数并检查返回结果
            result = target(pd.read_csv(DATA_DIR / "assignment.csv"))

            # 检查返回的结果是否包含所有必需的键
            expected_keys = {"status", "total_time"}
            assert expected_keys.issubset(result.keys()), f"返回结果应包含键：{expected_keys}"

            # 检查最优解状态：状态应为 Optimal
            assert result["status"] == "Optimal", "期望的状态应为 Optimal"

            assert abs(result["total_time"] - 70) < 1e-6, "最小消耗时间计算错误"

            self.test_results[test_name] = 1
            print(colored(f"恭喜你通过了习题5 {test_name} 测试。{sum(self.test_results.values())}/{len(self.test_results)}", "green"))

        except NotImplementedError as error:
            print(error)
        except Exception as e:
            print(colored(f"测试失败 {test_name}: {str(e)}", "red"))
