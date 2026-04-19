
from agent import agent_executor, HumanMessage
try:
    response = agent_executor.invoke({'messages': [HumanMessage(content='hi')]}, config={'configurable': {'thread_id': '1'}})
    print('SUCCESS')
except Exception as e:
    import traceback
    traceback.print_exc()

