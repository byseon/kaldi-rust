# Reviewing Codex changes

To open a pull request for human review, push the changes to a `codex/` branch in this repository. From the repository checkout, dispatch the workflow on `main` with the pushed branch, a title and a description.

```sh
gh workflow run open-codex-pr.yml --ref main \
  -f branch=codex/your-change \
  -f title='Describe the change' \
  -f body='Explain what changed and how you verified it.'
```

Open the pull request from the workflow run summary. GitHub lists `github-actions[bot]` as the PR author, so a maintainer can review and approve it with their own account before merging. Running the workflow again for the same branch returns its existing open PR.

For wheel verification and PyPI publishing, see the [release workflow guide](.github/workflows/README.md).
