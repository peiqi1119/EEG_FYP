# Data and maintenance policy

[Overview](../README.md) · [Project map](PROJECT_MAP.md)

## Keep original research evidence unchanged

- [data/raw_eeg/](../data/raw_eeg/): original EEG exports and matching sidecars.
- [data/questionnaire/](../data/questionnaire/): original questionnaire documents.
- [Report/](../Report/): original Word report and separate working drafts.
- [data/derived/](../data/derived/): versioned generated outputs, frozen joins,
  manifests, diagnostic records and saved numeric models.
- [results/](../results/): existing user-exported application results.

The private supervisor repository includes the authorized model, supporting data
and three EDF recordings needed for the built-in demo. All other study inputs
and outputs in these locations are excluded by the [ignore rules](../.gitignore).
Keep the repository private and share demo data only with authorized recipients.
Chat-only personal explanations should stay out of research reports and presentations.

## Preserve frozen evidence; remove only confirmed disposable material

Version suffixes represent historical outputs, not necessarily duplicates that
can be deleted. Keep the current pointer and prior results intact. New runs
need new output directories; refuse to overwrite nonempty run folders. Do not
rename participant documents, reassign frozen IDs, edit source ratings or alter
markers merely to standardize filenames.

The active [analysis pointer](../data/derived/ACTIVE_ANALYSIS.json) identifies the
all-352-trial dataset, features and original evaluation. It is not a universal
latest-file detector, and its historical deployment flag is not the authority
for the separately prepared demo bundle. Read the current
[prototype guide](../prototype/README.md) and [progress](../PROGRESS.md) together.

## Current, exploratory and historical are different

- The live Streamlit prototype uses the approved uniform ocular-SVR bundle and
  its matching experimental preprocessing. Starting it must not regenerate
  analysis data. The active research-statistics pointer remains unchanged.
- Feature/model exploration, amplitude diagnostics, acquisition inventory and
  ICA initialization stability are supplementary experiments, not automatic
  changes to the app or scientific validation. The later ocular-only application
  integration was a separate, explicit user-approved step.
- The earlier automated 66-trial subset and pilot review interface are retained
  as history, not the default study sample or mandatory investigator workflow.
- Invalidated numerical runs remain marked invalid; do not silently promote a
  conveniently named newer/older result.

See the local [output index](../data/derived/INDEX.md) for navigation. Do not
replace individual outputs and then claim old hashes still validate them.

Source organization may remove verified empty placeholders and regenerable
Python bytecode caches. Keep environments, editor configuration, unique exports,
original inputs, reports, numeric bundles and versioned research evidence.
Reuse the existing source and asset folders instead of making parallel trees.

## Git and source-only collaboration

Source, synthetic tests, general documentation and non-secret configuration
can be version controlled. Existing modified/untracked files are not automatically
staged or committed by organization or launch scripts. Review `git status` and
the staged diff before an explicitly requested commit/push.

Do not assume `.gitignore` removes data already tracked in history. Inspect any
suspected exposure before changing Git history; history rewriting and remote
deletion require a separately agreed scope. Nothing in this organization step
changes the remote repository.

## Scope of this organization

The long root README was relocated to [the workflow reference](WORKFLOW_REFERENCE.md),
with its local links adjusted. A shorter root overview, quick start, module map,
data policy, private output index and common-operation helper were added.
Python implementation modules are now grouped under the `tactisense` package;
root CLI and Streamlit launch wrappers remain available. Research-data paths,
model files, user launch notes, editor configuration and historical outputs were
not relocated. Historical manifests keep their original source hashes. No
dependencies were installed or upgraded, and no scientific results were recomputed.
