
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_core.language_models import BaseChatModel
from typing import Any

class FakeModel(BaseChatModel):
    def _generate(self, messages, stop, run_manager, **kwargs) -> Any: pass
    def bind_tools(self, tools, **kwargs): return self
    @property
    def _llm_type(self) -> str: return 'fake'

llm = FakeModel()
@tool('my_tool')
def my_tool(x: str) -> str:
    '''doc'''
    return x

try:
    create_react_agent(llm, [my_tool, {'googleSearch': {}}])
    print('Success')
except Exception as e:
    print(f'Error: {type(e).__name__} - {e}')

