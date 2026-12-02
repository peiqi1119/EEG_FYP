# Streamlit functional verification

Date: 2026-12-02. Scope: current local application and existing prediction engine;
no model changes, new cleaning, scientific recomputation or production certification.

Application: <http://127.0.0.1:8501/>. Start/stop instructions are in the
[quick start](QUICKSTART.md); the [prototype guide](../prototype/README.md)
documents input requirements and interpretation limits.

## Checks completed

| Check | Evidence / result |
|---|---|
| Local startup | Existing task invocation was unavailable in the tool context; the documented Python helper started Streamlit on 127.0.0.1:8501. HTTP returned 200; health endpoint returned `ok` |
| Initial guards | Browser showed prediction action disabled without required uploads |
| Held-out example | Real browser displayed the waveform, 14 channels, 128 Hz, 140 features and six prediction cards |
| Questionnaire comparison | Browser toggle displayed all six actual questionnaire ratings; model-selection and replay disclosures remained visible |
| Performance page | Real browser opened the historical evaluation page with baseline/model explanations and the performance table; automated test checked its six-row, seven-column MAE table |
| History restoration | Real browser displayed session history and restored a result to the prediction page with six cards; actual-rating toggle reset |
| Real upload | Uploaded one original study EDF and its matching event CSV to the separate test session. Processing returned six scores and correctly labeled the recognized recording/timing as saved held-out replay, not a new independent prediction test |
| Manual timing protection | Changing to manual timing cleared stale prediction cards; without explicit confirmation, the analyze action remained disabled |
| Result export content | Real engine result serialized and parsed successfully: six scores, model/source identifiers, target-family mapping and post-selection disclosure preserved; no raw EDF or waveform field |
| Download control | Browser download button was present and enabled. Native browser download completion and a saved file on disk were **not** verified |
| Automated Streamlit suite | All 13 existing UI/payload/launcher tests passed, covering upload/timing guards, errors, history, model labels, performance and export behavior |

The current numeric bundle ID was `630d7ffdbb2d02eb`. This verification did not
change model weights, study inputs, features, timing manifests or app source.
It did not restart or replace another user's running service: no 8501 listener
was found before startup. A separate browser session was used for the main
functional checks after an existing session showed active file selection.

The full 174-test suite had passed during the immediately preceding organization
step; it was not rerun for this browser-only verification. The current turn ran
the focused 13-test Streamlit suite and real browser/engine checks listed above.

## Remaining acceptance items

- Manually click **Download result JSON** in a normal browser and confirm the
  file is saved and opens correctly. Content validation is not file-save proof.
- Dedicated mobile/responsive and accessibility verification remains open;
  the functional browser checks used a desktop test viewport.
- The real upload check used an existing study recording. It does not establish
  predictive accuracy for an unseen participant or external dataset.

No new interface features or layout changes were introduced by these checks.
The prepared local server was left running for the user. Session history is
temporary and results should be downloaded before stopping the server.
