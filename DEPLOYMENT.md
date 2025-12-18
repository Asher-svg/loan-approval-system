# Deployment Guide for Loan Approval System

This guide will help you deploy your Loan Approval System to **Streamlit Cloud**, which is the easiest and free way to host Streamlit applications.

## Prerequisites

1.  A [GitHub](https://github.com/) account.
2.  A [Streamlit Cloud](https://share.streamlit.io/) account (you can sign up using your GitHub account).

## Step 1: Push your code to GitHub

I have already initialized a local Git repository and committed all your files (including the trained models). Now you need to push it to GitHub.

1.  **Create a new repository** on GitHub:
    *   Go to [github.com/new](https://github.com/new).
    *   Name it `loan-approval-system` (or any name you prefer).
    *   **Do not** check "Initialize this repository with a README" (you already have one).
    *   Click **Create repository**.

2.  **Push your local repository**:
    Copy the commands shown on GitHub under "…or push an existing repository from the command line" and run them in your terminal. They will look like this (replace `YOUR_USERNAME` with your actual GitHub username):

    ```bash
    git remote add origin https://github.com/YOUR_USERNAME/loan-approval-system.git
    git branch -M main
    git push -u origin main
    ```

## Step 2: Deploy to Streamlit Cloud

1.  Go to [share.streamlit.io](https://share.streamlit.io/).
2.  Click **New app**.
3.  Select your GitHub repository (`loan-approval-system`).
4.  **Main file path**: Enter `dashboard/app.py`.
    *   *Note: It might default to `streamlit_app.py` or `app.py`, make sure to change it to `dashboard/app.py`.*
5.  Click **Deploy!**.

## Step 3: Verify Deployment

Streamlit Cloud will install the dependencies from `requirements.txt` and start your app. This process usually takes 1-2 minutes.

Once deployed, you will see your dashboard live!

### Troubleshooting

*   **Models not found**: I have already updated `.gitignore` to ensure your trained models in the `models/` directory are uploaded to GitHub. If you retrain models locally, make sure to commit and push them again:
    ```bash
    git add models/
    git commit -m "Update models"
    git push
    ```
*   **Dependencies**: If the build fails, check the logs on Streamlit Cloud. It usually means a package version mismatch, but your `requirements.txt` looks standard and should work fine.
