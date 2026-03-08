#!/usr/bin/env python3

import os
import re
import csv
import sys
import json
import logging
import argparse
import unicodedata
from openai import OpenAI
from pypdf import PdfReader
from jobspy import scrape_jobs

keyword_counter = {}

class OpenAIClient():
    """Client for interaction with OpenAI API."""

    def __init__(self):
        """Initializes the LLMClient with the OpenAI API key."""
        self.openai_key = self._get_openai_key( )

    @staticmethod
    def _get_openai_key( ) -> str:
        """Get the OPENAI Key from the environment variables."""
        openai_key = os.environ.get( 'OPENAI_KEY', None )
        if openai_key is None:
            logging.error( "OPENAI_KEY is not set\n" )
            sys.exit(1)
        return openai_key


    def execute_prompt( self, message: str ) -> str:
        """Executes the prompt against the OpenAI API and returns the response."""
        client = OpenAI( api_key = self.openai_key )

        chat_completion = client.chat.completions.create(
            messages = [ { "role": "user", "content": message, } ],
            model="gpt-4o",
        )

        return chat_completion.choices[0].message.content.strip()

def green(text):
    return f"\033[32m{text}\033[0m"

def _read_resume( pdf_path: str) -> str:
    """Reads the content of the source file and returns to the caller."""
    reader = PdfReader(pdf_path)
    parts: List[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            parts.append(txt)

    text = "\n".join(parts)

    # Normalize whitespace a bit (PDF text can be a tad messy)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')

    return text


def _extract_keywords( llm_client, resume_text: str ) -> str:
    """Extracts high-level search keywords from the resume."""
    instructions = (
        "You are an expert technical recruiter and resume parser.\n"
        "Return ONLY text that matches the provided schema.\n"
        "Do not include any additional keys.\n"
        "\n"
        "Task:\n"
        "1) Produce a concise list of HIGH-LEVEL keywords suitable for job search queries.\n"
        "   - Focus on: target roles, core technologies (languages, ecosystems, etc.), domains,\n"
        "     methodologies, and standout specializations.\n"
        "   - 10–20 keywords only.\n"
        "   - Include no markdown, bullets, etc., only the comma-delimited keywords themselves.\n"
        "\n"
        "Do your best effort with the resume text that is provided below:\n"
        "\n"
        )

    response = llm_client.execute_prompt( instructions+resume_text )
   
    return response


def _extract_summary( llm_client, resume_text: str) -> str:
    """Extracts a high-level summary of the resume."""
    instructions = (
        "You are an expert technical recruiter and resume parser.\n"
        "Return ONLY text that matches the provided schema.\n"
        "Do not include any additional text or material.\n"
        "\n"
        "Task:\n"
        "1) Produce a brief summary of the resume text suitable for use in matching to\n"
        "   job descriptions.\n"
        "   - Focus on most recent employement, but cover the entire resume.\n"
        "   - No more than 4 paragraphs in total.\n"
        "   - Include no markdown, just the text itself.\n"
        "   - Do not use names or personal information.\n"
        "Do your best effort with the resume text that is provided below:\n\n"
    )

    response = llm_client.execute_prompt( instructions+resume_text )
   
    return response


def _extract_role(llm_client, resume_text: str) -> str:
    """Extract the role from the resume summary."""
    instructions = (
        "You are an expert technical recruiter and resume parser.\n"
        "Please review the following resume summary and identify\n"
        "the key role that the candidate fills.  This could be\n"
        "sofware engineer, firmware engineer, software architect,\n"
        "etc.  Please boil the resume down to a position and respond\n"
        "only with this position to assist in job search.\n\n"
    )

    role = llm_client.execute_prompt(instructions+resume_text)

    return role


def find_jobs(site: str, role: str) -> None:
    """Searches jobs and then checks the user's resume summary against those jobs to return the best ones."""
    jobs = scrape_jobs(
        site_name=[site],
        search_term=f"{role}", 
        results_wanted=200,
        is_remote=True,
        linkedin_fetch_description=True
    )
    print(green(f"Found {len(jobs)} jobs"), flush=True)

    return jobs


def _keyword_match_count(keywords, text: str) -> int:
    """Returns number of keywords found in text."""

    # normalize the text
    normalized_text = text.lower()

    matches = 0
    for kw in keywords:
        # build a word-boundary regex
        # re.escape handles +, ., (, etc.
        pattern = r'\b' + re.escape(kw) + r'\b'

        if re.search(pattern, normalized_text):
            matches += 1
            if kw in keyword_counter:
                keyword_counter[kw] += 1
            else:
                keyword_counter[kw] = 1

    return matches

def _emit_keyword_counter_histogram():
    for skill,count in sorted(keyword_counter.items(), key=lambda x: x[1], reverse=True)[:25]:
        print(green(f"  {skill:<25} : {count:>4}"), flush=True)
    print()


def compare_jobs(llm_client, resume_summary: str, keywords: str, jobs, threshold: int) -> str:
    """Given a resume summary and jobs DataFrame, find the comparable jobs."""
    prompt = (
        "You are an expert technical recruiter.  Please review the following\n"
        "candidate summary with the jobs that follow (deliniated by ---------).\n"
        "Each job has a Title, Company, URL, and a description of the job.  Use this\n"
        "description to match with the candidate's summary and provide only those\n"
        "jobs that match.  Please also note the role (don't recommand an Intern for\n"
        "a VP position, for example).  Please include the Title, Company, URL, and\n"
        "a short description for why the position is right for the candidate.\n\n"
        "Please also use the KEYWORDS to prioritize the jobs for consideration.\n"
        "Here's the candidate's summary:\n"
             )

    prompt = prompt + resume_summary + "\n\n"

    prompt = prompt + "KEYWORDS: " + keywords + "\n\n"

    prompt = prompt + "And here are the positions for review.\n"

    # split and clean keywords
    keyword_list = [k.strip().lower() for k in keywords.split(",") if k.strip()]

    for idx, job in jobs.iterrows():
        text = unicodedata.normalize('NFKD', job["description"]).encode('ascii', 'ignore').decode('ascii')
        matches = _keyword_match_count(keyword_list, text)
        if matches >= threshold:
            prompt = prompt + "---------\n"
            prompt = prompt + f"Title: {job["title"]} / Company {job["company"]}\n"
            prompt = prompt + f"URL: {job["job_url"]}\n"
            prompt = prompt + text + "\n\n"

    final = prompt[:29800]

    _emit_keyword_counter_histogram()

    response = llm_client.execute_prompt(final)

    print(green("\n"+response), flush=True)


def parse_arguments() -> argparse.Namespace:
    """Parses the command-line arguments."""
    parser = argparse.ArgumentParser( description='Analyze source files using a given goal.' )
    parser.add_argument( '--resume', required=True, default=None,
                         dest='resume', help='The resume pdf for analysis' )
    parser.add_argument( '--site', default="linkedin",
                         dest='site', help='Job site linkedin or indeed' )
    parser.add_argument( '--threshold', default='2',
                         dest='threshold', help='Keyword match threshold.' )
    return parser.parse_args( )

def main( ) -> None:
    """Main function for script execution."""
    args = parse_arguments( )

    # Parse resume
    print(green("Parsing resume..."), flush=True)
    resume_text = _read_resume( args.resume )

    if resume_text:
        llm_client = OpenAIClient( )

        # Extract the primary keywords (search terms) from the resume
        print(green("Extracting keywords from resume..."), flush=True)
        keywords = _extract_keywords(llm_client, resume_text)

        # Extract Resume summary for confidence checking
        print(green("Extracting resume summary..."), flush=True)
        summary = _extract_summary(llm_client, resume_text)

        # Extract the role
        print(green("Extracting primary role..."), flush=True)
        role = _extract_role(llm_client, summary)

        print(green(f"  {role}"), flush=True)

        # Find and match jobs
        print(green("Scraping jobs..."), flush=True)
        jobs = find_jobs(args.site, role)

        print(green("Matching jobs..."), flush=True)
        if len(jobs) > 0:
            compare_jobs(llm_client, summary, keywords, jobs, int(args.threshold))


if __name__ == "__main__":
    main( )

