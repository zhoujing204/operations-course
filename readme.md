# 运筹学课程资料

## 课程介绍

《运筹学》实验课面向计算机系一年级研究生，采用 Python 和 Jupyter Notebook 开展实验。课程共 12 课时，每次实验 4 课时，每课时 45 分钟。教学目标、实验内容与考核要求见[运筹学实验教学大纲](运筹学实验教学大纲.docx)。

## 课程实验内容

1. [数据分析（NumPy 和 pandas）](实验01-数据分析/实验1-数据分析.ipynb)　练习数组运算与条件选择，清洗和连接零售数据，按商品、日期和客户汇总。
2. [线性规划](实验02-线性规划/实验2-线性规划.ipynb)　清洗生产、投资、糖果和指派数据，使用 NumPy、pandas 和 PuLP 建立并求解连续与整数线性规划模型。
3. [非线性问题（神经网络）](实验03-神经网络/实验3-神经网络.ipynb)　从逻辑回归出发，用 NumPy 逐层构建深度神经网络，实现前向传播、交叉熵、反向传播和参数更新。

## 开发环境的安装

1. 安装Python SDK 3.13+, 下载安装地址：[www.python.org/downloads/](https://www.python.org/downloads/)
2. 打开Windows终端cmd，切换到课程的根目录`operations-course`，在终端cmd中运行下面的命令创建并激活Python虚拟环境：

   ```bash
   python -m venv venv
   "venv/Scripts/activate"
   ```

3. 在终端中运行命令： `pip install -r requirements.txt` 来安装课程需要的Python包。

4. 使用playwright安装Chromium浏览器，运行命令：

   ```bash
   set PLAYWRIGHT_DOWNLOAD_HOST=https://npmmirror.com/mirrors/playwright
   python -m playwright install chromium
   ```

5. 安装集成开发环境VS Code，下载安装地址：[code.visualstudio.com/download](https://code.visualstudio.com/download)

6. 在VS Code中安装课程需要的插件：

   - Python Extension Pack
   - Jupyter
   - Code Runner
   - Data Wrangler
   - Markdown All in One
   - Markdown Math
   - markdownlint
   - Print
   - vscode-icons
   - vscode-pdf
   - code spell checker
   - Markdown Preview Mermaid Support

7. 安装和配置版本控制工具git, 下载和安装地址: [https://git-scm.com/downloads](https://git-scm.com/downloads)

git配置方法如下：

```bash
git config --global user.name “[firstname lastname]”
git config --global user.email “[valid-email]”
```

## 课程材料的下载

1. 访问课程仓库主页：[github.com/zhoujing204/operations-course](https://github.com/zhoujing204/operations-course)
2. 运行下面的命令克隆课程仓库：

```bash
git clone https://github.com/zhoujing204/operations-course.git
```

如果没有安装git，也可以直接通过链接下载课程材料的压缩文件包：[下载链接](https://github.com/zhoujing204/operations-course/archive/refs/heads/main.zip)

## 实验代码的管理

由于实验室机房的电脑安装了还原卡，电脑重启后会恢复到启动时的状态，请及时在实验室电脑外的地方妥善保管好你编写的代码，这里介绍如何利用Github和Git管理你的代码：

1. 注册Github账号，地址：[github.com/signup](https://github.com/signup)，也可以码云来作为远程仓库：[gitee.com](https://gitee.com/)
2. 在编写完成一段代码后，使用下面的命令（需要安装配置好git）保存到本地仓库（注意本地仓库的代码会被还原卡还原，不安全）:

   ```bash
   git add .
   git commit -m "编写文字描述你完成的代码"
   ```

   使用下面的命令本地仓库恢复你保存的代码:

   ```bash
   git checkout filename
   ```

3. 在VS Code集成开发环境中登录你的GitHub账号，运行下面的命令将本地仓库同步到远程仓库:

   ```bash
   git push
   ```

4. 使用下面的命令可以从远程仓库下载和更新代码到本地仓库：

```bash
git pull
```

## 生成并提交实验报告

1. 在 Jupyter Notebook 中核对学生信息，完成实验并保存文件。
2. 运行报告生成与提交单元格。程序生成 PDF，在每页添加“计算机科学与工程学院运筹学实验报告”页眉和页码，并将报告提交至 LabDrop。
3. 确认提交回执，按页面提示完成在线测验。若提交失败，可根据提示检查本地 PDF 和网络连接后重试。

## 参考资料

1. 在线课程

   - 数据科学课程：[课程主页](https://www.coursera.org/specializations/data-science-python)
   - Git课程：[课程主页](https://www.coursera.org/programs/sobma/learn/introduction-git-github)
   - 线性规划课程：[课程主页](https://www.coursera.org/programs/sobma/learn/linear-programming-and-approximation-algorithms)
2. 参考书籍

   - Python编程：从入门到实践（第3版） – [美] 埃里克 • 马瑟斯（Eric Matthes）
   - 流畅的 Python（第2版） – [巴西] 卢西亚诺 • 拉马略
   - Practical Statistics for Data Scientists 50+ Essential Concepts Using R and Python
   - Python for Data Analysis(第2版)

### 自动上报代码测试成绩

报告提交单元格会将本次代码测试成绩（`stu_grade`）和测试满分一并提交至 LabDrop。各实验按原始分值上报，在线答题成绩由服务器计算并关联。

提交后的答题入口使用本次报告对应学生的免登录凭证。若服务器未返回凭证，
会保留报告成功回执并说明原因，不再打开可能沿用其他学生登录状态的普通答题链接。
同一课程已有正式名单中的学生，学号、姓名和班级一致时可在新学期自动识别，
无需教师重复核实；修改 Notebook 学生信息后请先保存再提交。

### 项目回归测试

在已安装 `requirements.txt` 的开发环境中，从项目根目录运行：

```sh
PYTHONPATH=.:tests python -m pytest tests -q
```

实验一使用 `DataAnalysisSuite` 进行八道题的自测和评分，每题 12.5 分。实验二使用 `LinearProgrammingSuite`，六项测试通过三项计 100 分，全部通过计 200 分。
实验三使用 `NeuralNetworkSuite`，习题一至八为逻辑回归，习题九至十四为深度网络的初始化、ReLU 激活函数和前向传播。14 道编程题等权，按通过题数折算为百分制并取整。交叉熵、反向传播和参数更新由五段实验讲解演示，不计分。
各实验的 Notebook 评分器
由 `grade_all_tests()` 调用，不是 pytest 可直接收集的用例。不要把未完成的学生
习题当作项目回归失败。
`Python进阶学习/10-testing-your-code` 和 Pygame 示例的单元测试需在各自目录运行；
后者可设置 `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`，依赖 `pygame`，前者
的文件删除示例还需要 `pytest-mock`。交互式 `key_test.py` 是键盘调试程序，不是
自动化测试，不能让 pytest 导入后等待关闭窗口。
