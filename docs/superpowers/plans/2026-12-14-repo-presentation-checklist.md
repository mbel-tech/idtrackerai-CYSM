# Repo Presentation Checklist Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Apply the five "small ones" from the cold email (community files, README badges, README figure, short About description, Discussions decision) to all seven public `mbel-tech` repos, wherever an item actually helps that repo.

**Architecture:** There are two lanes for each repo.
- **PR lane:** file changes (`.github/` templates, `CODE_OF_CONDUCT.md`, README badges and figure). Each repo gets one branch and one draft PR, and nothing merges without Martina.
- **Settings lane:** the About description and Discussions. These are `gh api -X PATCH` calls that go live immediately, so each one runs only after Martina approves the exact value. Discussions stay off everywhere.

**Tech Stack:** GitHub issue forms (YAML), Markdown, shields.io / GitHub Actions badge URLs, `gh api` REST, Playwright (for screenshots of the two static web apps).

**Spec:** The five-item list from the conversation of 2026-12-14, plus Martina's answers:
- CoC contact: the same address that Track2Data's `CODE_OF_CONDUCT.md` already shows (approved for idtrackerai-CYSM).
- README figure for idtrackerai-CYSM: Martina supplies the "after" frame.
- idtrackerai-CYSM description: option A, written out under Task 2.
- Scope: all public repos.

## Global Constraints

- **Branches:**
  - idtrackerai-CYSM: work on `fatina-del-codice/vigilant-bardeen-hhgxf2`; its default branch is `master`.
  - Every other repo: its default branch is `main`. Open a new branch `claude/repo-presentation-<unix-time>` there.
- **Push access:** the six other repos are currently cloned read-only under `/home/user/mbel-tech/`. Before any write, call `add_repo` with `access:"push"` and re-clone into `/home/user/<repo>`.
- **Community files:** copy the house style from `mbel-tech/Track2Data`:
  - `CODE_OF_CONDUCT.md` is the 3-line Contributor Covenant 2.1 pointer.
  - `.github/ISSUE_TEMPLATE/config.yml` has `blank_issues_enabled: true`.
- **CoC contact line:** copy line 5 of Track2Data's `CODE_OF_CONDUCT.md` verbatim ("To report a conduct concern, contact the maintainer at …"). Use it only in `CODE_OF_CONDUCT.md`, never in templates or the README.
  - Martina approved it for idtrackerai-CYSM.
  - For the-great-IHC-leap-forward and no-stress-MA-concentration-calculator, confirm in a card before writing it.
- **Email check:** run `git add <explicit paths> && git grep --cached -n "@gmail\.com"`. Plain `git grep` skips untracked files.
  - Baseline on idtrackerai-CYSM is no hits, so afterwards the only hit should be `CODE_OF_CONDUCT.md`.
- **Staging:** always `git add` explicit paths, never `-A` or `.`. This plan file stays untracked.
- **Disclaimers:** never drop "Unofficial" or "not affiliated" wording from anything idtrackerai-CYSM shows publicly.
- **Badges:** add a CI badge only if that workflow's latest run on the default branch has `conclusion == "success"`. Check with `gh api "repos/mbel-tech/<repo>/actions/workflows/<file>/runs?branch=<default>&per_page=1" --jq '.workflow_runs[0].conclusion'`.
- **No invented content:**
  - Never make up a figure or a result image.
  - A screenshot is allowed only when it shows real software, such as the static web apps in this repo.
- **Discussions:** leave them off on all repos. To turn them on later: `gh api -X PATCH repos/mbel-tech/<repo> -F has_discussions=true`.

## Applicability Matrix

Values come from the clones on 2026-12-14. Rows marked "unchecked" could not be read: the API returned 403 for unattached repos.

| Repo | Community files | Badges | README figure | Description | Discussions |
|---|---|---|---|---|---|
| idtrackerai-CYSM | **Add** CoC, issue form, PR template (has CONTRIBUTING only; profile 57%) | **Add** PyPI + tests (`tests.yml` green on master 2026-11-30) | **Add**: `docs/images/app-thresholding-hard.png` + Martina's frame | **Shorten** (251 chars) | Off |
| Track2Data | Already complete | **Add** CI + release (has none) | **Add** `docs/guide/images/09-preview-heatmap.png` | Unchecked: review in Task 8 | Off |
| the-great-IHC-leap-forward | **Add** CoC + bug form + PR template | Has DOI, Tests, License, Release: no change | Has logo only. Optional: a guide screenshot if one exists. Not in scope. | Unchecked | Off |
| no-stress-MA-concentration-calculator | **Add** CoC + bug form only (a user-facing tool) | **Add** License (no CI workflow; not on PyPI) | **Add** a Playwright screenshot of the web version (`docs/`) | Unchecked | Off |
| icbf-planner | Skip: the event is over (July 2026). It also has no LICENSE file. | Skip | Skip | Unchecked | Off |
| choice-exp | Skip: analysis code for a published paper; issues aren't its support channel | **Add** code DOI (`zenodo.25010119`) + data DOI (`zenodo.22162227`) + License | Skip: a figure from the paper isn't the repo's to show | Unchecked | Off |
| exe-trout-pain-exp | Skip (same reason as choice-exp) | **Add** DOI (`zenodo.24136844`) + License | Skip | Unchecked | Off |

## Review Focus

1. **A malformed issue-form YAML fails silently.** GitHub falls back to a blank issue without an error. Pin it by parsing every form with Python and checking the required keys (Task 1 Step 2, Task 4 Step 2).
2. **A red CI badge.** A failing CI badge is worse than none. Pin it with the Global Constraints run check, executed just before each commit that adds a badge.
3. **The README image renders on GitHub but breaks on PyPI.** idtrackerai-CYSM's `pyproject.toml` has `readme = "README.md"`, and PyPI can't resolve relative image paths. Use absolute `https://raw.githubusercontent.com/mbel-tech/idtrackerai-CYSM/master/...` URLs and check them with `curl -sI` after merge (Task 3 Step 4).
4. **The disclaimer is lost from the shorter description.** Pin it by asserting that the new string contains "Unofficial" before the PATCH (Task 2 Step 1).
5. **Email exposure beyond what Martina approved.** Pin it with the Global Constraints email check after each repo's changes. The only allowed hit is `CODE_OF_CONDUCT.md`, plus anything that existed before this plan.

---

### Task 1: idtrackerai-CYSM community files (PR lane)

**Files:**
- Create: `CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/config.yml`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `.github/pull_request_template.md`

**Contents:**
- `CODE_OF_CONDUCT.md`: the Track2Data text plus the CoC contact line.
- `config.yml`:
  - `blank_issues_enabled: true`.
  - One `contact_links` entry: name "Problem with unmodified idtracker.ai?", url `https://gitlab.com/polavieja_lab/idtrackerai/-/issues`, about "Only if it reproduces without this fork: see the README notice."
- `bug_report.yml`:
  - name "Bug report"; title prefix `"[Bug] "`; label `bug`.
  - Required fields:
    - `version` (input, "Output of `pip show idtrackerai-CYSM`")
    - `backend` (dropdown: Thresholding / Detectron2 Mask R-CNN / SAM 3 / YOLO / External contours file)
    - `os` (input)
    - `gpu` (input, "GPU and CUDA version, or 'none'")
    - `what_happened` (textarea)
    - `log` (textarea, `render: text`)
  - Opening markdown: restate the README's "don't send fork problems upstream" notice.
- PR template:
  - Sections "What and why" and "Test plan".
  - Checklist:
    - `pytest` passes
    - docs updated if behaviour changed
    - upstream identity-tracking code untouched, or the reason it was touched

- [ ] **Step 1: Write the four files.**
- [ ] **Step 2: Validate the forms.** Run:
  `python -c "import yaml,sys; f=yaml.safe_load(open('.github/ISSUE_TEMPLATE/bug_report.yml')); assert {'name','description','body'}<=f.keys() and all('id' in b for b in f['body'] if b['type']!='markdown'); yaml.safe_load(open('.github/ISSUE_TEMPLATE/config.yml')); print('ok')"`
  Expected: `ok`
- [ ] **Step 3: Check the email appears only in the CoC.** Stage the four paths and run the email check. Expected: only `CODE_OF_CONDUCT.md`.
- [ ] **Step 4: Commit** with the message `Add code of conduct, bug report form and PR template`.

### Task 2: idtrackerai-CYSM description (Settings lane)

**Value, verbatim:** `idtracker.ai fork: animal outlines from Detectron2 Mask R-CNN or SAM 3 instead of thresholding. Unofficial.` (107 characters)

- [ ] **Step 1: Check the value.** Run `python -c "s='''<value>'''; assert 'Unofficial' in s and len(s)<=120; print(len(s))"`. Expected: `107`
- [ ] **Step 2: Get Martina's go-ahead in a card.** It is a live change. On approval, run:
  `gh api -X PATCH repos/mbel-tech/idtrackerai-cysm -f description='<value>'`
- [ ] **Step 3: Verify.** Run `gh api repos/mbel-tech/idtrackerai-cysm --jq .description`. Expected: the value.
- [ ] **Step 4: Leave `pyproject.toml`'s `description` unchanged.** PyPI shows the long form in full and keeps the "not affiliated" sentence. Note this in the PR body.

### Task 3: idtrackerai-CYSM badges and figure (PR lane)

**Files:**
- Modify: `README.md`, in the badge block at lines 5–8 and after the "Why" section's first paragraph.
- Create: `docs/images/readme-after.png` (Martina's frame).

- [ ] **Step 1: Add the badges after the existing four.** Before adding, run the CI check from Global Constraints. Expected: `success`.
  - `[![PyPI](https://img.shields.io/pypi/v/idtrackerai-CYSM)](https://pypi.org/project/idtrackerai-CYSM/)`. PyPI has only pre-releases (`6.0.15a0.post1`, `.post2`), so the badge shows `6.0.15a0.post2`.
  - Have Martina confirm the badge in the PR's rich diff preview.
  - `[![tests](https://github.com/mbel-tech/idtrackerai-CYSM/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/mbel-tech/idtrackerai-CYSM/actions/workflows/tests.yml)`
- [ ] **Step 2: Get the frame.** Ask Martina in a card to upload one frame with model outlines drawn, from the same footage as `app-thresholding-hard.png` if possible.
  - Save it as `docs/images/readme-after.png`.
  - If none arrives, stop this step and ship the PR without the figure.
- [ ] **Step 3: Insert a two-image table.**
  - Left: `app-thresholding-hard.png`, captioned "Thresholding: 13 blobs, no fish".
  - Right: `readme-after.png`, with a caption Martina confirms.
  - Use absolute raw URLs on `master`, and alt text that describes what each image shows.
  - `readme-after.png` will look broken in the PR preview until merge, because its URL points at `master`. Say so in the PR body.
- [ ] **Step 4: Verify the images will load.** After merge, run `curl -sI <each raw URL> | head -1`. Expected: `HTTP/2 200`. The PyPI page updates only on the next release.
- [ ] **Step 5: Commit, push, open a draft PR.**
  - Commit Tasks 1 and 3 on the branch, then push with `git push -u origin fatina-del-codice/vigilant-bardeen-hhgxf2`.
  - Open a draft PR to `master` whose body lists Tasks 1–3.

### Task 4: the-great-IHC-leap-forward community files (PR lane)

**Files:** the same four as Task 1.
- The bug form fields are version (the app's About screen or release tag), OS (Windows / Mac / command line), stage that failed, what happened, and log.
- No upstream contact link.
- The PR template checklist adds "`tests.yml` passes".

- [ ] **Step 1: Get push access.** Call `add_repo` with push access, clone the repo, and create the branch.
- [ ] **Step 2: Write the files and validate them** with the Task 1 Step 2 command (adjust the path).
- [ ] **Step 3: Run the email check.** Commit, push, and open a draft PR.

### Task 5: Track2Data badges and figure (PR lane)

Use the `update-track2data-docs` skill for the README edit, since it governs that file.

- [ ] **Step 1: Get push access** (add_repo with push access, clone, branch). Check that `ci.yml` is green on `main`.
  - Also run `gh api repos/mbel-tech/Track2Data/releases/latest --jq '.tag_name,.prerelease'`.
  - If it returns 404 or a prerelease, drop the Release badge.
  - The figure has been viewed: the Preview & Diagnostics screen, with a trajectory and an occupancy heatmap in a round arena.
- [ ] **Step 2: Add the badges and the figure.**
  - Badges: CI (`ci.yml`), Release (`img.shields.io/github/v/release/mbel-tech/Track2Data`), License MIT.
  - Figure: `docs/guide/images/09-preview-heatmap.png` under the tagline, with descriptive alt text.
- [ ] **Step 3: Check that every relative image path resolves.** Run `test -f` on each.
- [ ] **Step 4: Commit, push, and open a draft PR.**

### Task 6: no-stress-MA-concentration-calculator (PR lane)

**Files:**
- Create: `CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/config.yml`, `.github/ISSUE_TEMPLATE/bug_report.yml` (fields: desktop or web version, OS, what you entered, expected vs. got), `docs/images/web-version.png`
- Modify: `README.md`

- [ ] **Step 1: Get push access,** clone, and create the branch.
- [ ] **Step 2: Take the screenshot.** Serve `docs/` with `python -m http.server`, load it in Playwright at 1280×800, paste the example from `examples/` into the inputs, and save the screenshot.
  - Only show real output from the app.
  - If the page can't run offline, skip the figure.
- [ ] **Step 3: Add a License badge and the figure** under the "Two ways to use it" list. Validate the YAML and run the email check.
- [ ] **Step 4: Commit, push, and open a draft PR.**

### Task 7: choice-exp and exe-trout-pain-exp badges (PR lane, one PR each)

- [ ] **Step 1: Get push access** and clone both repos.
- [ ] **Step 2: Add badges under the H1.**
  - choice-exp:
    - A "code" badge for `10.5281/zenodo.25010119` (the code archive, README line 243).
    - A "data" badge for `10.5281/zenodo.22162227` (the dataset).
    - Use `https://img.shields.io/badge/code-10.5281%2Fzenodo.25010119-blue` and `https://img.shields.io/badge/data-10.5281%2Fzenodo.22162227-blue`, each linked to its `https://doi.org/...`.
  - exe-trout-pain-exp:
    - A "data" badge for `10.5281/zenodo.24136844`.
    - No code DOI exists yet.
  - MIT license badge.
- [ ] **Step 3: Check the README still renders.** For each DOI, run `curl -sI https://doi.org/<doi> | head -1`; expect a 302. Commit, push, and open a draft PR.

### Task 8: Descriptions for the other six (Settings lane)

- [ ] **Step 1: Read the current descriptions.** After the push attaches in Tasks 4–7, run `gh api repos/mbel-tech/<repo> --jq '.description|length, .description'` for each.
- [ ] **Step 2: Propose replacements.** For any description over 120 characters, or empty, write a candidate of at most 120 characters, taken from the README's first paragraph. Ask Martina in one card listing every change.
- [ ] **Step 3: Apply and verify.** Run the approved PATCHes, then check each one as in Task 2 Step 3.
  - icbf-planner gets no push attach in this plan. Martina edits its description by hand if she wants to.

### Task 9: Post-merge verification (after Martina merges each PR)

- [ ] **Step 1: Check community files.** For each repo with new community files, run `gh api repos/mbel-tech/<repo>/community/profile --jq '.health_percentage, .files'`.
  - Expected: `issue_template` and `pull_request_template` are non-null.
  - A pointer-style CoC may not register as `code_of_conduct`, so promise no percentage.
- [ ] **Step 2: Check the issue chooser.** Open `https://github.com/mbel-tech/<repo>/issues/new/choose`. Expected: "Bug report" is listed, plus the upstream link on idtrackerai-CYSM.
- [ ] **Step 3: Check badges and images** on each repo's page (Review Focus items 2 and 3).

## Execution notes

- Martina's input is collected in cards:
  - the frame (Task 3)
  - the figure caption (Task 3)
  - every live PATCH (Tasks 2 and 8)
- Subscribe to each draft PR after it opens.
- The plan file itself is not committed.
