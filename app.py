import os
from smolagents import CodeAgent, DuckDuckGoSearchTool, InferenceClientModel

HF_TOKEN = os.getenv("HF_TOKEN")

agent = CodeAgent(tools=[DuckDuckGoSearchTool()], model=InferenceClientModel())

user_input = input("What type of party would you like to build?\n")

agent.run(user_input)