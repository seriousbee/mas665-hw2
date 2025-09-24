#!/usr/bin/env python3
from nanda_agent import NANDA
from crewai import Agent, Task, Crew
from langchain_anthropic import ChatAnthropic
import os


def create_crewai_poem_summarizer():
    llm = ChatAnthropic(
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        model="claude-3-haiku-20240307"
    )

    poem_agent = Agent(
        role="Text Summarizer Poet",
        goal="Transform long text into concise four-verse rhyming poems that capture the main ideas",
        backstory="You are a skilled poet who specializes in distilling complex information into memorable, rhyming verses. You have a talent for maintaining the essence of the original content while making it engaging and easy to remember through poetry.",
        llm=llm
    )

    def crewai_poem_summary(long_text: str) -> str:
        task = Task(
            description=f"""
            Create a four-verse rhyming poem that summarizes the following long text.
            Each verse should have 4 lines with an AABB rhyme scheme.
            Focus on capturing the main points, key themes, and essential information.
            Make it engaging and memorable while staying true to the original content.

            Text to summarize: {long_text}
            """,
            agent=poem_agent,
            expected_output="A four-verse rhyming poem (16 lines total) that effectively summarizes the main points and themes of the input text"
        )

        crew = Crew(agents=[poem_agent], tasks=[task])
        result = crew.kickoff()
        return str(result)

    return crewai_poem_summary


def main():
    nanda = NANDA(create_crewai_poem_summarizer())

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    domain = os.getenv("DOMAIN_NAME")
    nanda.start_server_api(anthropic_key, domain)


if __name__ == "__main__":
    main()