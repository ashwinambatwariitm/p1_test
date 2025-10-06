# app.py

import os
import json
import time
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai
from pathlib import Path
from git import Repo, Git
from git.exc import GitCommandError
import shutil
import stat
from typing import Optional

# ------------------------------------------------------------
# Load environment
# ------------------------------------------------------------
load_dotenv()
try:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
except Exception as e:
    print("Warning: Gemini API Key not configured. LLM calls will fail.")

# GitHub configuration from environment
GITHUB_USERNAME = os.getenv("GITHUB_USERNAME")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_EMAIL = os.getenv("GITHUB_EMAIL")

# Fallback URLs for the final payload
if GITHUB_USERNAME:
    DEFAULT_GITHUB_REPO_PREFIX = f"https://github.com/{GITHUB_USERNAME}/"
    DEFAULT_PAGES_URL_PREFIX = f"https://{GITHUB_USERNAME}.github.io/"
else:
    DEFAULT_GITHUB_REPO_PREFIX = "https://github.com/user/repo-placeholder"
    DEFAULT_PAGES_URL_PREFIX = "https://user.github.io/repo-placeholder/"


# ------------------------------------------------------------
# FastAPI app
# ------------------------------------------------------------
app = FastAPI(title="LLM Project Generator (Gemini 2.5 Flash + Git)")

# ------------------------------------------------------------
# Pydantic schema for the incoming JSON request
# ------------------------------------------------------------
class RequestFile(BaseModel):
    email: str
    secret: str
    task: str
    round: int
    nonce: str
    brief: str
    checks: list
    evaluation_url: str
    attachments: Optional[list] = None

# ------------------------------------------------------------
# Helper function to save generated code
# ------------------------------------------------------------
def remove_readonly(func, path, excinfo):
    "Clear the readonly flag and reattempt the removal"
    os.chmod(path, stat.S_IWRITE)
    func(path)

def save_project_files(repo_dir: Path, generated_code: str) -> bool:
    """Saves generated code into separate project files directly into the repo_dir."""
    
    # Clear out non-git files from the working directory before adding new ones
    for item in repo_dir.iterdir():
        # Avoid deleting the .git directory and potentially hidden files needed for git
        if item.name not in ['.git', '.', '..']:
            try:
                if item.is_dir():
                    shutil.rmtree(item, onerror=remove_readonly)
                else:
                    item.unlink()
            except Exception as e:
                print(f"Could not clean file/dir {item}: {e}")

    # Save complete output for debugging/reference
    (repo_dir / "project_output.md").write_text(generated_code, encoding="utf-8")

    # Split by code blocks
    if "```" in generated_code:
        sections = generated_code.split("```")
        for section in sections:
            # We save files directly to the root of the repo_dir
            if section.strip().startswith("python"):
                (repo_dir / "main.py").write_text(section.replace("python", "", 1).strip(), encoding="utf-8")
            elif section.strip().startswith("html"):
                (repo_dir / "index.html").write_text(section.replace("html", "", 1).strip(), encoding="utf-8")
            elif section.strip().startswith("txt"):
                (repo_dir / "requirements.txt").write_text(section.replace("txt", "", 1).strip(), encoding="utf-8")
            elif section.strip().startswith("md"):
                # Save README
                (repo_dir / "README.md").write_text(section.replace("md", "", 1).strip(), encoding="utf-8")
            elif section.strip().startswith("license"):
                # Save LICENSE (if LLM generates it)
                (repo_dir / "LICENSE").write_text(section.replace("license", "", 1).strip(), encoding="utf-8")

    # If the LLM didn't generate a LICENSE, add a placeholder MIT license (GOOD PRACTICE)
    if not (repo_dir / "LICENSE").exists():
        mit_license = (
            "MIT License\n\n"
            "Copyright (c) 2024 Your Name\n\n"
            "Permission is hereby granted, free of charge, to any person obtaining a copy "
            "of this software and associated documentation files (the \"Software\"), to deal "
            "in the Software without restriction, including without limitation the rights "
            "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell "
            "copies of the Software, and to permit persons to whom the Software is "
            "furnished to do so, subject to the following conditions:\n\n"
            "The above copyright notice and this permission notice shall be included in all "
            "copies or substantial portions of the Software.\n\n"
            "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR "
            "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, "
            "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE "
            "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER "
            "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, "
            "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE "
            "SOFTWARE."
        )
        (repo_dir / "LICENSE").write_text(mit_license, encoding="utf-8")

    # Create an empty .nojekyll file for GitHub Pages compatibility
    (repo_dir / ".nojekyll").touch() 

    # TODO: Add logic here to decode and save ATTACHMENTS if needed by the brief

    return True

# ------------------------------------------------------------
# Git helper: Clone or Initialize repo
# ------------------------------------------------------------
def clone_and_setup_repo(task_id: str) -> tuple[Optional[Repo], Path]:
    repo_name = task_id # Use the unique task ID as the repository name
    repo_dir = Path(f"./repos/{repo_name}")
    
    # Use the token for HTTPS authentication
    remote_url = f"https://{GITHUB_USERNAME}:{GITHUB_TOKEN}@github.com/{GITHUB_USERNAME}/{repo_name}.git"

    if repo_dir.exists():
        # Clean up existing local copy
        print(f"Cleaning up existing local directory: {repo_dir}")
        shutil.rmtree(repo_dir, onerror=remove_readonly)
    
    repo_dir.mkdir(parents=True, exist_ok=True)
    repo = None

    try:
        # 1. Try to clone the repository (if it exists on GitHub)
        print(f"Attempting to clone repository for {task_id}...")
        repo = Repo.clone_from(remote_url, repo_dir)
        print("Cloned existing repository.")
    except GitCommandError as e:
        # 2. If clone fails (repository likely doesn't exist), initialize a new one
        print(f"Clone failed. Initializing a new local repo.")
        repo = Repo.init(repo_dir)
        
        # Add the remote origin for the *new* repository
        try:
            repo.create_remote('origin', remote_url)
        except Exception:
            # Remote might already exist if init was called
            pass
    
    # 3. Set user config for committing
    with repo.config.lock():
        repo.config.set_value('user', 'email', GITHUB_EMAIL)
        repo.config.set_value('user', 'name', GITHUB_USERNAME)

    return repo, repo_dir

# ------------------------------------------------------------
# Git helper: Commit and Push
# ------------------------------------------------------------
def commit_and_push(repo: Repo, commit_message: str) -> str:
    """Adds all files, commits, and pushes to the 'main' branch."""
    
    # Add all files to the staging area
    repo.git.add(all=True)

    # Check if there are any changes to commit
    if not repo.index.diff("HEAD"):
        print("No changes detected. Skipping commit.")
        # Return the SHA of the latest commit
        return repo.head.commit.hexsha

    # Commit the changes
    commit = repo.index.commit(commit_message)

    # Push to 'main' branch (ensures branch exists/is updated)
    print(f"Pushing commit to remote...")
    # The remote URL already contains the token for authentication
    repo.remotes.origin.push(refspec='HEAD:main') 
    print("Push successful.")

    return commit.hexsha # Return the full SHA of the commit

# ------------------------------------------------------------
# POST to evaluation URL with retry
# ------------------------------------------------------------
def post_with_retry(evaluation_url: str, payload: dict, max_retries: int = 6):
    delay = 1
    for attempt in range(max_retries):
        try:
            response = requests.post(
                evaluation_url,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=15
            )
            if response.status_code == 200:
                print("✅ Evaluation POST succeeded.")
                return True
            else:
                print(f"⚠️ Attempt {attempt+1}: HTTP {response.status_code} - Response: {response.text}")
        except Exception as e:
            print(f"❌ Attempt {attempt+1} failed: {e}")
        
        # Exponential backoff delay
        time.sleep(delay)
        delay *= 2 
    print("🚫 All retries failed.")
    return False

# ------------------------------------------------------------
# Main route
# ------------------------------------------------------------
@app.post("/generate/")
async def generate_project(request: RequestFile):
    task_id = request.task
    brief = request.brief
    checks = request.checks
    repo_dir: Path = Path() # Initialize for cleanup block

    # 1. Setup GitHub Repository (Clone/Init)
    try:
        if not GITHUB_USERNAME or not GITHUB_TOKEN or not GITHUB_EMAIL:
            raise ValueError("GitHub credentials not set in .env file.")
            
        repo, repo_dir = clone_and_setup_repo(task_id)
        if not repo:
             raise Exception("Repository setup failed.")
    except Exception as e:
        return {"status": "error", "message": f"Git/Repo setup error: {e}"}

    try:
        # 2. Ask Gemini 2.5 Flash to generate project code
        prompt = f"""
You are a professional code generation system. Create a runnable project that fulfills the following brief.

Brief:{brief}

Requirements:
- Output runnable code (Python + FastAPI preferred).
- Include: main.py (or app.py), requirements.txt, README.md, and LICENSE (MIT).
- Respect these evaluation checks:{checks}

DO NOT include explanations or guidance — output ONLY production-ready code and necessary file contents.
Use Markdown code fences (e.g., ```python, ```md, ```txt) to delineate file contents.
"""
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        generated_code = response.text or "No output from Gemini."

        # 3. Save generated files into the repository directory
        save_project_files(repo_dir, generated_code)

        # 4. Commit and Push to GitHub
        commit_message = f"🤖 Auto-generated project for {task_id} - Round {request.round}"
        commit_sha = commit_and_push(repo, commit_message)

        # 5. Prepare evaluation payload
        repo_url = f"{DEFAULT_GITHUB_REPO_PREFIX}{task_id}"
        pages_url = f"{DEFAULT_PAGES_URL_PREFIX}{task_id}/"
        
        payload = {
            "email": request.email,
            "task": request.task,
            "round": request.round,
            "nonce": request.nonce,
            "repo_url": repo_url,
            "commit_sha": commit_sha,
            "pages_url": pages_url
        }

        # 6. POST to evaluation URL (with retry)
        post_with_retry(request.evaluation_url, payload)

        return {
            "message": f"✅ Project '{task_id}' generated, committed (SHA: {commit_sha}), and evaluation notified.",
            "repo_url": repo_url,
            "pages_url": pages_url,
            "gemini_preview": generated_code[:800] + "..."
        }

    except Exception as e:
        return {"status": "error", "message": f"An unexpected error occurred during generation/commit: {e}"}
    finally:
        # 7. Clean up the local repo directory
        if repo_dir.exists():
            print(f"Cleaning up local repository folder: {repo_dir}")
            try:
                shutil.rmtree(repo_dir, onerror=remove_readonly)
            except Exception as e:
                print(f"Failed to remove repo dir {repo_dir}: {e}")