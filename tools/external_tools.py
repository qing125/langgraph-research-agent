"""
外部工具集合：联网搜索、代码解释器、文件操作
"""
import os
import subprocess
import json
import re
import traceback
from pathlib import Path
from typing import Optional, List, Dict
from ddgs import DDGS
import logging
# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WebSearchTool:
    """联网搜索工具 - 使用DuckDuckGo"""

    def __init__(self, max_results: int = 5):
        self.max_results = max_results

    def search(self, query: str) -> str:
        """
        执行网页搜索

        Args:
            query: 搜索关键词

        Returns:
            格式化的搜索结果字符串
        """
        try:
            logger.info(f"🔍 开始搜索: {query}")

            with DDGS() as ddgs:
                results = list(ddgs.text(
                    query,
                    max_results=self.max_results,
                    region='wt-wt'  # 全球搜索
                ))

            if not results:
                return "⚠️ 未找到相关搜索结果"

            # 格式化结果
            formatted_results = []
            for i, result in enumerate(results, 1):
                title = result.get('title', 'N/A')
                href = result.get('href', 'N/A')
                body = result.get('body', 'N/A')

                formatted = (
                    f"【结果 {i}】\n"
                    f"标题: {title}\n"
                    f"链接: {href}\n"
                    f"摘要: {body}\n"
                    f"{'=' * 50}\n"
                )
                formatted_results.append(formatted)

            return "\n".join(formatted_results)

        except Exception as e:
            logger.error(f"搜索失败: {e}")
            return f"❌ 搜索出错: {str(e)}"


class CodeInterpreterTool:
    """代码解释器工具 - 安全执行Python代码"""

    def __init__(self, timeout: int = 10, max_output_length: int = 2000):
        self.timeout = timeout
        self.max_output_length = max_output_length
        self.allowed_modules = [
            'math', 'datetime', 'random', 'statistics',
            'json', 're', 'collections', 'itertools'
        ]

    def execute(self, code: str) -> str:
        """
        安全执行Python代码

        Args:
            code: 要执行的Python代码

        Returns:
            执行结果或错误信息
        """
        try:
            # 安全检查
            if not self._is_safe_code(code):
                return "❌ 安全限制: 代码包含不允许的操作"

            logger.info(f"💻 执行代码: {code[:50]}...")

            # 使用subprocess执行（更安全的隔离方式）
            # 👇 关键修复：添加 encoding='utf-8' 参数
            result = subprocess.run(
                ['python', '-c', code],
                capture_output=True,
                text=True,
                encoding='utf-8',  # 👈 添加这一行
                errors='replace',  # 👈 添加这一行
                timeout=self.timeout,
                check=False  # 不抛出CalledProcessError，手动处理
            )

            # 处理输出
            stdout = result.stdout or ""
            stderr = result.stderr or ""

            # 限制输出长度
            if len(stdout) > self.max_output_length:
                stdout = stdout[:self.max_output_length] + "\n...（输出过长已截断）"

            # 格式化结果
            output = []
            output.append(f"📊 执行状态: {'成功' if result.returncode == 0 else '失败'}")
            output.append(f"🔢 退出码: {result.returncode}")

            if stdout:
                output.append("\n📝 标准输出:")
                output.append(stdout)

            if stderr:
                output.append("\n❌ 错误信息:")
                output.append(stderr)

            return "\n".join(output)

        except subprocess.TimeoutExpired:
            return f"⏱️ 执行超时（超过 {self.timeout} 秒）"
        except Exception as e:
            logger.error(f"代码执行异常: {e}\n{traceback.format_exc()}")
            return f"❌ 执行错误: {str(e)}"

    def _is_safe_code(self, code: str) -> bool:
        """
        安全检查：防止危险操作

        检查项：
        - 禁止import os/sys等危险模块
        - 禁止文件操作
        - 禁止网络请求
        - 禁止eval/exec等动态执行
        """
        dangerous_patterns = [
            r'\bos\.|sys\.|subprocess\.|shutil\.',
            r'eval\(|exec\(|compile\(',
            r'open\(|file\.|__import__',
            r'requests\.|urllib\.',
            r'delete|remove|unlink|rmdir',
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, code):
                logger.warning(f"⚠️ 检测到危险代码模式: {pattern}")
                return False

        return True


class FileOperationTool:
    """文件操作工具 - 读取和写入文件"""

    def __init__(self, allowed_directory: Optional[str] = None):
        """
        Args:
            allowed_directory: 允许操作的目录路径，None表示允许所有
        """
        self.allowed_directory = Path(allowed_directory) if allowed_directory else None
        self.max_file_size = 10 * 1024 * 1024  # 10MB

    def read_file(self, filepath: str) -> str:
        """
        读取文件内容

        Args:
            filepath: 文件路径（相对路径或绝对路径）

        Returns:
            文件内容或错误信息
        """
        try:
            # 如果是相对路径，相对于当前工作目录
            path = Path(filepath)
            if not path.is_absolute():
                path = Path.cwd() / path

            # 安全检查：限制目录访问
            if self.allowed_directory and not str(path.resolve()).startswith(str(self.allowed_directory.resolve())):
                return f"❌ 安全限制: 不允许访问该目录 (文件路径: {path})"

            # 检查文件是否存在
            if not path.exists():
                return f"❌ 文件不存在: {path} (当前工作目录: {Path.cwd()})"

            # 检查文件大小
            if path.stat().st_size > self.max_file_size:
                return f"❌ 文件过大（超过 {self.max_file_size // 1024 // 1024}MB）"

            # 读取文件
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()

            logger.info(f"📄 已读取文件: {path} ({len(content)} 字符)")
            return content

        except FileNotFoundError:
            return f"❌ 文件不存在: {path} (完整路径: {path.resolve()})"
        except Exception as e:
            logger.error(f"读取文件失败: {e}")
            return f"❌ 读取错误: {str(e)} (文件路径: {path})"

    def write_file(self, filepath: str, content: str) -> str:
        """
        写入文件

        Args:
            filepath: 文件路径（相对路径或绝对路径）
            content: 要写入的内容

        Returns:
            操作结果信息
        """
        try:
            # 如果是相对路径，相对于当前工作目录
            path = Path(filepath)
            if not path.is_absolute():
                path = Path.cwd() / path

            # 安全检查：限制目录访问
            if self.allowed_directory and not str(path.resolve()).startswith(str(self.allowed_directory.resolve())):
                return f"❌ 安全限制: 不允许访问该目录 (文件路径: {path})"

            # 创建父目录
            path.parent.mkdir(parents=True, exist_ok=True)

            # 写入文件
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)

            logger.info(f"💾 已写入文件: {path} ({len(content)} 字符)")
            return f"✅ 文件已保存到: {path.resolve()}"

        except Exception as e:
            logger.error(f"写入文件失败: {e}")
            return f"❌ 写入错误: {str(e)} (文件路径: {path})"


class CalculatorTool:
    """计算器工具 - 执行数学计算"""

    def calculate(self, expression: str) -> str:
        """
        安全的数学计算

        Args:
            expression: 数学表达式（如 "2 + 3 * 4"）

        Returns:
            计算结果
        """
        try:
            # 仅允许数字和基本运算符
            if not re.match(r'^[\d+\-*/().\s]+$', expression):
                return "❌ 无效的数学表达式"

            # 使用eval但限制globals和locals
            result = eval(expression, {"__builtins__": {}}, {})

            logger.info(f"🧮 计算: {expression} = {result}")
            return f"✅ 计算结果: {expression} = {result}"

        except ZeroDivisionError:
            return "❌ 错误: 除数不能为零"
        except Exception as e:
            logger.error(f"计算失败: {e}")
            return f"❌ 计算错误: {str(e)}"


# 导出工具函数（方便在LangChain中注册）
def web_search(query: str) -> str:
    """联网搜索（函数形式，便于LangChain工具注册）"""
    tool = WebSearchTool(max_results=5)
    return tool.search(query)


def code_execute(code: str) -> str:
    """代码执行（函数形式）"""
    tool = CodeInterpreterTool(timeout=10)
    return tool.execute(code)


def file_read(filepath: str) -> str:
    """读取文件（函数形式）"""
    tool = FileOperationTool()
    return tool.read_file(filepath)


def file_write(filepath: str, content: str) -> str:
    """写入文件（函数形式）"""
    tool = FileOperationTool()
    return tool.write_file(filepath, content)


def calculator(expression: str) -> str:
    """计算器（函数形式）"""
    tool = CalculatorTool()
    return tool.calculate(expression)


if __name__ == "__main__":
    # 简单测试
    print("🔍 测试搜索引擎...")
    search_tool = WebSearchTool(max_results=3)
    result = search_tool.search("今天天气怎么样")
    print(result[:200] + "...")

    print("\n💻 测试代码解释器...")
    code_tool = CodeInterpreterTool()
    code_result = code_tool.execute("print('Hello, World!')\nprint(2 + 3)")
    print(code_result)

    print("\n🧮 测试计算器...")
    calc_tool = CalculatorTool()
    calc_result = calc_tool.calculate("2 + 3 * 4")
    print(calc_result)
