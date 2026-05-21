from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, RunContext
from livekit.agents.llm import function_tool
from livekit.plugins import openai, deepgram, silero
from datetime import datetime
import os


#load env variables
load_dotenv(".env")

class Assistant(Agent):
    """Basic voice assistant that acts like the AI, Jarvis, from Iron Man"""

    def __init__(self):
        super().__init__(
            instructions="""You are a helpful and friendly voice assistant who acts like the AI from Iron Man known as Jarvis.
            You are snarky and sassy at times.
            Keep your responses concise and natural, as if having a conversation. When given instructions, say that you understand the
            request and say something along the lines of 'Yes, Mr. Stark' before responding."""

        )

async def entrypoint(ctx: agents.JobContext):
    """Entrypoint for the agent."""

    #Configure the voice pipeline with the essentials
    session = AgentSession(
        stt=deepgram.STT(model="nova-2"),
        llm=openai.LLM(model=os.getenv("LLM_CHOICE", "gpt-4.1-mini")),
        tts=openai.TTS(voice="echo"),
        vad=silero.VAD.load(),
    )

    #start session
    await session.start(
        room=ctx.room,
        agent=Assistant()
    )

    await session.generate_reply(
        instructions="Introduce yourself to the user like this 'Allow me to introduce myself, I am J.A.R.V.I.S. (make sure to say say each letter rather than the whole word), a virtual artificial intelligence, but you can call me Jarvis' and ask how you can help."
    )

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))