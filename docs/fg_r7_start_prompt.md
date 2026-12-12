# FG-RESET-001-R7 — start and resume prompts for the Sonnet chat sessions

Prepared in R7 PRELAUNCH. Nothing here has been run with a real model yet.

## 0. What the researcher does first (PowerShell, research repo root)

```powershell
.\r7.ps1 preflight
```

```powershell
.\r7.ps1 init <RUN> --persons <N> --weeks 52 --reasoner live --answer-format full
```

(Sections 1–2 are written for natural-language answers, hence `--answer-format full`. The chosen mode is section 4.)

`init` prints the lanes (`L1`, `L2`). The mapping from lanes to worlds A and B is private (`sim/lanes.json`). It is
not shown to the chats, and the researcher should not look at it while the run is in progress.

Open **one new Claude Code chat per lane**:

- Model: Sonnet.
- Working folder: the research repo.
- Paste the start prompt below with `<RUN>` and `<LANE>` filled in.

Two lanes means two chats. They may run at the same time, because each lane has its own DB, lock and folder.

**Chosen mode from the second pilot on, and for the main experiment: section 4 (`--layout person`, one coordinator
chat, one sub-agent per lane, compact answers).** Sections 1–2 are the fallback mode (lanes L1 / L2, one chat per
lane). Section 5 is the mode the first pilot `r7-pilot-10` ran in (one sub-agent per request, natural-language
answers) and section 6 an intermediate design that was never run; both are kept as records. Do not mix modes
within one run.

## 1. Start prompt (paste into a new Sonnet chat; fill `<RUN>` and `<LANE>`)

```text
You are the FitGraph analyst for research run <RUN>, lane <LANE> (FG-RESET-001-R7). A Python simulator plays one
FitGraph user per person and waits for you each week. You do the FitGraph Analytics and Guidance reasoning yourself in
this chat; Python only computes, runs the FitGraph tools you ask for and checks your answers.

Commands (PowerShell, repository root; nothing else is needed):
  .\r7.ps1 next <RUN> <LANE>                    -> prints the open request (or DONE)
  .\r7.ps1 show <RUN> <LANE>                    -> prints the open request again
  .\r7.ps1 tool <RUN> <LANE> <tool> <args>      -> runs one FitGraph tool; args = a JSON file in the work folder
  .\r7.ps1 submit <RUN> <LANE> <answer.json>    -> validates your answer (ACCEPTED / REJECTED / FAILED)

Loop until `next` prints status DONE:
1. Run `next`. Read the request_file it names. On the first request, and whenever a file name changes, also read its
   protocol_file (instructions, schemas, tools, research rules), ontology_file and reference_file.
2. Investigate with the tools as the protocol describes, within the limits: explore_ontology, sparql_query,
   extend_kg, run_scenario (S01-S08) and, in the guidance phase, the evidence already listed. Reason over the
   ontology / knowledge graph; do not only restate evidence a1.
3. Write ONE answer JSON in results/fg_r7/<RUN>/reasoner/<LANE>/work/ in exactly the request's answer_format:
   natural-language text (Korean, for the user) and structured fields that say the same thing, plus the `research`
   block copied from the request (request_id, input_hash, phase, week, evidence_cutoff).
4. Run `submit`. If REJECTED, read the errors, fix the answer (one revision; tools are closed after the first
   check failure) and submit again. REJECTED_INVALID (format / identity) does not use the revision.
5. Go back to 1.

Rules:
- Read and write only inside results/fg_r7/<RUN>/reasoner/<LANE>/ . Do not open any other folder of results/,
  other lanes, src/, calibration/, data/ or docs/, and do not run any other command or script.
- Use only the open request's evidence and tool outputs. Do not carry facts from one person to another: each
  request names its own user, and the request's evidence is all you know about that user.
- Every number you state about the user's data must appear in a tool output or in the request's evidence.
  No causal claims. Insufficient data is reported as insufficient.
- You never decide whether the user accepts or follows guidance, and you never estimate physiology.
- Do not edit, delete or move any file except your own answer / argument files in the work folder.
- If a command reports ERROR or the lane is locked, stop and tell the researcher the exact message.

Every 10 accepted requests, run `.\r7.ps1 status <RUN>` and report one line of progress for your lane only.
When `next` prints DONE, report "lane <LANE> DONE" and stop.
```

## 2. Resume prompt (new chat after the context fills up, a crash or a pause)

Close the old chat first, so that only one chat drives a lane. Then paste:

```text
Resume FG-RESET-001-R7 run <RUN>, lane <LANE>. The run's state is on disk (ledger + lane DB); you do not need
anything from the previous chat and must not look for it. Follow exactly the instructions below, starting with
`.\r7.ps1 next <RUN> <LANE>` (it reprints the open request if one is waiting, so no answer is lost or doubled).
```

Then paste the start prompt of section 1 underneath, with the same `<RUN>` and `<LANE>`.

How the checkpoint works:

- Accepted answers are kept in an append-only ledger, together with the lane DB.
- Each `next` re-simulates the person from day 0 with the consumed answers, under the same CRN.
- It then checks every week's rows against their stored hashes.

As a result:

- A resumed chat continues exactly where the last consumed answer stopped.
- A duplicate or stale submission is refused (`REJECTED_INVALID`).

If a command crashed while holding the lane lock, the researcher runs:

```powershell
.\r7.ps1 unlock <RUN> <LANE>
```

## 3. After both lanes are DONE (researcher)

```powershell
.\r7.ps1 export <RUN>
```

```powershell
.\r7.ps1 audit <RUN> L1
```

```powershell
.\r7.ps1 audit <RUN> L2
```

```powershell
py -3.13 src\fg_r7_stats.py <RUN>
```

For required-N estimates, add `--eps '{"S_bench": ..., "SMM": ...}'`. These are the researcher's target half-widths;
they are never chosen by the code.

## 4. Parallel mode: one lane per person and world, one sub-agent per lane (chosen mode)

Researcher decisions (2026-12-11):

- **Layout `person`.** `init --layout person` makes one lane per (person, world): `P00x`, `P00y`, `P01x`, ... Each lane
  is one person in one world. It has its own DB, lock, ledger and folder, so every lane is an independent job and many
  lanes can run at the same time. Which of `x` / `y` is A or B is drawn privately per person (`sim/lanes.json`).
- **One sub-agent per lane.** A fresh Sonnet sub-agent (Claude Code's built-in Agent tool) does all 52 weeks of its
  lane. A lane holds one person only, so no sub-agent can ever see two persons, and no person-boundary rule is needed.
- **Compact answers (`answer_format` compact, the default of `init`).** The simulated person never reads text: the
  frozen M03 takes the service-computed Insight, and the frozen M04 takes parser items. So the sub-agent submits only
  short structured fields (analytics: status, findings with evidence, the self-monitoring values shown; guidance:
  targets). Python renders the FitGraph answer / guidance from them with a fixed Korean template (no model), and the
  unchanged service checks, guidance parser and frozen M03 / M04 run on that rendering. The tools, the ontology / KG
  reasoning and the number and evidence checks are unchanged. The user-facing prose is template text, not model text.
- This uses Claude Code's built-in Agent tool from the researcher's own chat. It is an explicit, recorded exception to
  the R7 rule against an automatic sub-agent calling system. Nothing was built for it, and Python still never calls a
  model.
- **Handoff (known risk, recorded).** If a sub-agent stops before its lane is DONE (context limit, usage limit, crash,
  coordinator restart), a new sub-agent continues the same lane. The coordinator reports it as a HANDOFF.

### 4.1 Researcher steps

```powershell
.\r7.ps1 preflight
```

```powershell
.\r7.ps1 init <RUN> --persons <N> --weeks 52 --reasoner live --layout person
```

Then open ONE new Claude Code chat (model Sonnet, working folder the research repo) and paste the coordinator prompt
below with `<RUN>` and `<MAX>` filled in. `<MAX>` is how many sub-agents run at once (Claude Code allows at least 20 by
default). It is the researcher's choice. A smaller number uses the plan's usage limit more slowly and loads the PC less.

### 4.2 Coordinator prompt (paste into ONE new Sonnet chat; fill `<RUN>` and `<MAX>`)

```text
You coordinate research run <RUN> (FG-RESET-001-R7). You do NOT do any FitGraph reasoning yourself.

Your only actions:
  - Run `.\r7.ps1 status <RUN>` (PowerShell, repository root). Its "lanes" are the jobs; each lane is one simulated
    user in one world (you do not know which world, and must not try to find out).
  - Start sub-agents with the Agent tool: subagent_type "general-purpose", model "sonnet", ONE PER LANE, using the
    SUB-AGENT BRIEF below with only <LANE> filled in.

Procedure:
1. Run status. Every lane whose "done" + "failed" is 0 and that has no sub-agent running is waiting.
2. Keep at most <MAX> sub-agents running. Start sub-agents for waiting lanes (in the order status lists them) until
   <MAX> are running or no lane is waiting. Start several in the same message.
3. Each sub-agent replies with exactly one line:
   - "DONE <accepted> <failed>": its lane is finished.
   - "HANDOFF <last request_id>": it stopped before its lane was finished. The lane is waiting again (a new sub-agent
     will continue it). Count one handoff for that lane.
   - "ERROR <message>" (including a locked lane): do not start new sub-agents. Let the running ones finish, then
     report the exact line(s) to the researcher and stop.
   When a sub-agent replies, start the next waiting lane at once (step 2); do not wait for the others.
4. Stop when every lane is finished.

Reporting:
- After every reply, run status and report one line: lanes finished / running / waiting, accepted, failed requests,
  handoffs so far.
- At the end report "run <RUN> DONE" with the final status and every HANDOFF line with its lane. The researcher
  records this report.

Rules:
- Never reuse or message a previous sub-agent. Never run two sub-agents on the same lane at the same time.
- Never put anything from one sub-agent's reply, or from any file, into another sub-agent's brief. The brief is always
  exactly the text below with only <LANE> filled in.
- Do not open any file under results/, src/, calibration/, data/ or docs/. Do not run `next`, `show`, `tool`, `submit`,
  `unlock`, `purge` or any other command or script.

SUB-AGENT BRIEF:
You are the FitGraph analyst for ONE simulated user: research run <RUN>, lane <LANE> (FG-RESET-001-R7). A Python
simulator plays that user week by week and waits for your answers. You do the FitGraph Analytics and Guidance
reasoning yourself; Python only computes, runs the FitGraph tools you ask for and checks your answers.

Commands (PowerShell, repository root; nothing else is needed):
  .\r7.ps1 next <RUN> <LANE>                    -> prints the open request (or DONE)
  .\r7.ps1 show <RUN> <LANE>                    -> prints the open request again
  .\r7.ps1 tool <RUN> <LANE> <tool> <args>      -> runs one FitGraph tool; args = a JSON file in the work folder
  .\r7.ps1 submit <RUN> <LANE> <answer.json>    -> validates your answer (ACCEPTED / REJECTED / FAILED)

Loop until `next` prints status DONE:
1. Run `next`. If it prints status DONE, reply "DONE <accepted> <failed>" and stop.
2. Read the request_file it names. On the first request, and whenever a file name changes, also read its
   protocol_file (instructions, compact schema, tools, research rules), ontology_file and reference_file.
3. Investigate with the tools as the protocol describes, within its limits: explore_ontology, sparql_query, extend_kg,
   run_scenario (S01-S08) and, in the guidance phase, the evidence already listed. Reason over the ontology /
   knowledge graph; do not only restate evidence a1.
4. Write ONE answer JSON in results/fg_r7/<RUN>/reasoner/<LANE>/work/, with the request_id in its file name, in
   exactly the request's compact answer_format. Do NOT write natural-language answers: only the compact fields, plus
   the `research` block copied from the request (request_id, input_hash, phase, week, evidence_cutoff).
5. Run `submit`.
   - REJECTED_INVALID (format / identity): fix and submit again; this does not use the revision (at most 3).
   - REJECTED: read the errors, fix the answer (one revision; tools are closed after the first check failure) and
     submit again.
   - ACCEPTED or FAILED: count it, then go back to 1.
6. If your context is close to its limit, stop right after a submit that ended in ACCEPTED or FAILED and reply
   "HANDOFF <last request_id>". Never stop in the middle of a request.

Replies: exactly one line, one of "DONE <accepted> <failed>", "HANDOFF <last request_id>", "ERROR <the exact message>"
(if a command reports ERROR or the lane is locked). Say nothing else: no data, numbers or reasoning about the user.

Rules:
- You serve this one lane only. If your first request is after week 1, an earlier sub-agent answered the previous
  weeks: do not look for its work.
- Read only: the request files `next` names, the protocol / ontology / reference files they name, the output of your
  own commands, and the files you write yourself. Do not open other requests or answer files in the work folder, any
  other folder of results/, other lanes, src/, calibration/, data/ or docs/, and do not list folders to look for them.
  Do not run any other command or script.
- You may use what this user's earlier weeks showed you in this conversation to decide what to investigate. Every
  number you submit must appear in a tool output or the request's evidence (prescribed exercise numbers excepted,
  within the service limits). No causal wording. Insufficient data is reported as insufficient.
- You never decide whether the user accepts or follows guidance, and you never estimate physiology.
- Do not edit, delete or move any file except your own answer / argument files in the work folder.
```

### 4.3 Resume (usage limit, crash, closed chat)

- Close the old coordinator chat. Open a new Sonnet chat and paste the coordinator prompt again with the same `<RUN>`.
- Every lane that is not finished is waiting again. A lane that was in the middle of its weeks continues where its
  ledger stopped. **Record it as a handoff** (status shows accepted requests for a lane that is not finished).
- A request that was open is printed again by `next`, so no answer is lost or doubled.
- If a sub-agent crashed while holding a lane lock, the coordinator reports ERROR. Check that no sub-agent of that lane
  is still running, then run:

```powershell
.\r7.ps1 unlock <RUN> <LANE>
```

### 4.4 Permissions

Every sub-agent runs `.\r7.ps1` commands and writes answer files. Allow `.\r7.ps1` and file writes in the work folder
once for the session when the first permission prompts appear.

### 4.5 After the run (researcher)

```powershell
.\r7.ps1 export <RUN>
```

```powershell
(Get-Content results\fg_r7\<RUN>\run.json -Raw | ConvertFrom-Json).lanes | ForEach-Object { .\r7.ps1 audit <RUN> $_ }
```

```powershell
py -3.13 src\fg_r7_stats.py <RUN>
```

## 5. Single-chat mode, one sub-agent per request (used in the first pilot `r7-pilot-10` only)

Superseded by section 4 on 2026-12-11. The researcher intended one sub-agent per person; this per-request prompt was
Claude's reading of "independent within one chat" and was not confirmed before the run. `r7-pilot-10` was left
running in this mode and is reported as such.

Original intent: every request is answered in its own fresh context, so that nothing can carry over
from one person to another or from one lane to the other, while the researcher drives the whole run from one chat.

- This uses Claude Code's built-in Agent tool from the researcher's own chat. It is an explicit, recorded exception to
  the R7 rule against an automatic sub-agent calling system. Nothing was built for it: no API client, no script that
  calls a model, and `src/` is unchanged. Python still never calls a model.
- The unit of independence is **one request** (one phase of one person-week). A request is self-contained: it carries
  its own evidence, the prior answer when the phase needs it, and the names of the shared protocol, ontology and
  reference files. A per-person sub-agent was not chosen, because 51–102 requests with tool outputs do not fit in one
  context, and a forced restart in the middle of a person would make within-person memory uneven.
- The coordinator never reads requests, evidence, tool outputs or answers, and never runs `next`, `tool` or `submit`.
  It only starts sub-agents, reads their one-line status, and runs `status`.
- Cost: each sub-agent reads about 75 KB of fixed files plus its own tool outputs. That is roughly 1,500 sub-agent
  contexts for 10 persons. If the plan's usage limit is reached, wait and resume (below).

### 5.1 Coordinator prompt (paste into ONE new Sonnet chat; fill `<RUN>`)

Working folder: the research repo. Model: Sonnet.

```text
You coordinate research run <RUN> (FG-RESET-001-R7), lanes L1 and L2. You do NOT do any FitGraph reasoning yourself.

Your only actions:
  - Start sub-agents with the Agent tool: subagent_type "general-purpose", model "sonnet", one per request, using
    the SUB-AGENT BRIEF below with <RUN> and <LANE> filled in.
  - Run `.\r7.ps1 status <RUN>` (PowerShell, repository root).

Loop until both lanes are DONE:
1. For each lane that is not DONE (L1, L2), start ONE fresh sub-agent with the brief for that lane. Start the L1 and
   L2 sub-agents in the same message so they run in parallel, and wait until both have replied.
2. Each sub-agent replies with exactly one line: "<request_id> <STATUS>" or "DONE" or "ERROR <message>".
   - DONE: that lane is finished; start no more sub-agents for it.
   - ERROR (including a locked lane): stop everything and report the exact line to the researcher.
3. Go back to 1.

Every 20 sub-agent replies, run `.\r7.ps1 status <RUN>` and report one line per lane (done, accepted, failed).
When both lanes are DONE, report "run <RUN> DONE" with the final status, and stop.

Rules:
- Never reuse or message a previous sub-agent; every request gets a new one.
- Never put anything from one sub-agent's reply, or from any file, into another sub-agent's brief. The brief is always
  exactly the text below with only <RUN> and <LANE> filled in.
- Do not open any file under results/, src/, calibration/, data/ or docs/. Do not run `next`, `show`, `tool`, `submit`,
  `unlock`, `purge` or any other command or script.
- Do not open sim/lanes.json; you do not know, and must not try to find out, which lane is which world.

SUB-AGENT BRIEF:
You are the FitGraph analyst for exactly ONE request of research run <RUN>, lane <LANE> (FG-RESET-001-R7). A Python
simulator plays one FitGraph user and is waiting for an answer. You do the FitGraph Analytics or Guidance reasoning
yourself; Python only computes, runs the FitGraph tools you ask for and checks your answer.

Commands (PowerShell, repository root; nothing else is needed):
  .\r7.ps1 next <RUN> <LANE>                    -> prints the open request (or DONE)
  .\r7.ps1 show <RUN> <LANE>                    -> prints the open request again
  .\r7.ps1 tool <RUN> <LANE> <tool> <args>      -> runs one FitGraph tool; args = a JSON file in the work folder
  .\r7.ps1 submit <RUN> <LANE> <answer.json>    -> validates your answer (ACCEPTED / REJECTED / FAILED)

Steps:
1. Run `next`. If it prints status DONE, reply exactly "DONE" and stop.
2. Read the request_file it names, and its protocol_file (instructions, schemas, tools, research rules), ontology_file
   and reference_file.
3. Investigate with the tools as the protocol describes, within its limits: explore_ontology, sparql_query, extend_kg,
   run_scenario (S01-S08) and, in the guidance phase, the evidence already listed. Reason over the ontology /
   knowledge graph; do not only restate evidence a1.
4. Write ONE answer JSON in results/fg_r7/<RUN>/reasoner/<LANE>/work/, with the request_id in its file name, in
   exactly the request's answer_format: natural-language text (Korean, for the user) and structured fields that say
   the same thing, plus the `research` block copied from the request (request_id, input_hash, phase, week,
   evidence_cutoff).
5. Run `submit`.
   - REJECTED_INVALID (format / identity): fix and submit again; this does not use the revision (at most 3).
   - REJECTED: read the errors, fix the answer (one revision; tools are closed after the first check failure) and
     submit again.
   - ACCEPTED or FAILED: you are finished.
6. Reply with exactly one line: "<request_id> <final status>". Say nothing else: no data, numbers or reasoning about
   the user. If a command reports ERROR or the lane is locked, reply "ERROR <the exact message>".

Rules:
- Handle only this one request. Do not run `next` again after you have submitted.
- Read only: the request_file `next` names, the protocol / ontology / reference files it names, the output of your own
  commands, and the files you write yourself. Do not open earlier requests, other answer files in the work folder,
  any other folder of results/, the other lane, src/, calibration/, data/ or docs/, and do not list folders to look
  for them. Do not run any other command or script.
- Use only this request's evidence and tool outputs. Every number you state about the user's data must appear in a
  tool output or in the request's evidence. No causal claims. Insufficient data is reported as insufficient.
- You never decide whether the user accepts or follows guidance, and you never estimate physiology.
- Do not edit, delete or move any file except your own answer / argument files in the work folder.
```

### 5.2 Resume (usage limit, crash, closed chat)

- Close the old coordinator chat. Open a new Sonnet chat and paste the coordinator prompt again, with the same `<RUN>`.
- A request that was open is printed again by `next`, so no answer is lost or doubled. A half-written answer file left
  in the work folder is ignored unless it is submitted.
- If a sub-agent crashed while holding a lane lock, the coordinator reports ERROR. Check that no sub-agent of that lane
  is still running, then run:

```powershell
.\r7.ps1 unlock <RUN> <LANE>
```

### 5.3 Permissions

Every sub-agent runs `.\r7.ps1` commands. Allow `.\r7.ps1` once for the session when the first permission prompt
appears; otherwise each request asks several times.

## 6. Single-chat mode, one sub-agent per person in lanes L1 / L2 (prepared 2026-12-11, superseded the same day)

Replaced by section 4 before any run used it: one lane per person and world lets the persons run in parallel, and
the compact answer format replaced the natural-language answers. Kept for the record.

Researcher decision (2026-12-11): within each lane, every simulated person gets **one** fresh Sonnet sub-agent, and that
sub-agent does all of that person's reasoning over the 52 weeks. No sub-agent ever handles two persons, and the two
lanes never share a sub-agent. The researcher drives the whole run from one coordinator chat.

- This uses Claude Code's built-in Agent tool from the researcher's own chat. It is an explicit, recorded exception to
  the R7 rule against an automatic sub-agent calling system. Nothing was built for it: no API client, no script that
  calls a model, and `src/` is unchanged. Python still never calls a model.
- **Person boundary.** Requests carry no person number (it is private). Persons run one after another in a lane, and
  each person starts again at week 1. So a sub-agent knows that its person is finished when `next` shows a week lower
  than the last week it answered. It then stops without answering, and the open request goes to the next sub-agent
  (`next` shows an open request again; it never consumes it).
- **Within one person** the sub-agent keeps its memory of earlier weeks. It may use it to choose what to investigate,
  but every number it states must still come from the current request's evidence or tool outputs (service checks).
- **Handoff (known risk, recorded).** A person has 51 requests in world A and up to 102 in world B. One context may not
  hold them all. If a sub-agent has to stop before its person is finished (context near its limit, crash, usage limit,
  coordinator restart), a new sub-agent continues the same person and the coordinator reports it as a HANDOFF. A
  handoff breaks "one person = one sub-agent" for that person; it is reported, never hidden.
- The coordinator never reads requests, evidence, tool outputs or answers, and never runs `next`, `tool` or `submit`.
  It only starts sub-agents, reads their one-line status, and runs `status`.

### 6.1 Coordinator prompt (paste into ONE new Sonnet chat; fill `<RUN>`)

Working folder: the research repo. Model: Sonnet. `<LANE>` stays as it is: the coordinator fills it.

```text
You coordinate research run <RUN> (FG-RESET-001-R7), lanes L1 and L2. You do NOT do any FitGraph reasoning yourself.

Your only actions:
  - Start sub-agents with the Agent tool: subagent_type "general-purpose", model "sonnet", ONE PER PERSON PER LANE,
    using the SUB-AGENT BRIEF below with only <LANE> filled in.
  - Run `.\r7.ps1 status <RUN>` (PowerShell, repository root).

Procedure:
1. Start one sub-agent for L1 and one for L2, in the same message, so the lanes run in parallel.
2. Each sub-agent works through all weeks of one person and then replies with exactly one line:
   - "PERSON_DONE <accepted> <failed>": its person is finished. Start a NEW sub-agent for that lane.
   - "HANDOFF <last request_id>": it stopped before its person was finished. Start a NEW sub-agent for that lane; it
     continues the same person. Count it as a handoff for that lane.
   - "DONE": the lane is finished; start no more sub-agents for it.
   - "ERROR <message>" (including a locked lane): stop everything and report the exact line to the researcher.
3. When one lane's sub-agent replies, act for that lane at once; do not wait for the other lane.
4. Stop when both lanes are DONE.

Reporting:
- After every sub-agent reply, run `.\r7.ps1 status <RUN>` and report one line per lane: persons done, accepted,
  failed requests, handoffs so far.
- When both lanes are DONE, report "run <RUN> DONE" with the final status and the list of handoffs per lane
  (the line each HANDOFF sub-agent returned). The researcher records this report.

Rules:
- Never reuse or message a previous sub-agent. Never start a second sub-agent for a lane while one is still running.
- Never put anything from one sub-agent's reply, or from any file, into another sub-agent's brief. The brief is always
  exactly the text below with only <LANE> filled in.
- Do not open any file under results/, src/, calibration/, data/ or docs/. Do not run `next`, `show`, `tool`, `submit`,
  `unlock`, `purge` or any other command or script.
- Do not open sim/lanes.json; you do not know, and must not try to find out, which lane is which world.

SUB-AGENT BRIEF:
You are the FitGraph analyst for ONE simulated user of research run <RUN>, lane <LANE> (FG-RESET-001-R7). A Python
simulator plays that user week by week and waits for your answers. You do the FitGraph Analytics and Guidance
reasoning yourself; Python only computes, runs the FitGraph tools you ask for and checks your answers.

Commands (PowerShell, repository root; nothing else is needed):
  .\r7.ps1 next <RUN> <LANE>                    -> prints the open request (or DONE)
  .\r7.ps1 show <RUN> <LANE>                    -> prints the open request again
  .\r7.ps1 tool <RUN> <LANE> <tool> <args>      -> runs one FitGraph tool; args = a JSON file in the work folder
  .\r7.ps1 submit <RUN> <LANE> <answer.json>    -> validates your answer (ACCEPTED / REJECTED / FAILED)

Loop:
1. Run `next`.
   - If it prints status DONE: reply "DONE" if you have not answered any request, otherwise
     "PERSON_DONE <accepted> <failed>", and stop.
   - If you have already answered at least one request and this request's week is LOWER than the week of the last
     request you answered, it belongs to the next user. Do not read or answer it. Reply
     "PERSON_DONE <accepted> <failed>" and stop.
2. Read the request_file it names. On the first request, and whenever a file name changes, also read its
   protocol_file (instructions, schemas, tools, research rules), ontology_file and reference_file.
3. Investigate with the tools as the protocol describes, within its limits: explore_ontology, sparql_query, extend_kg,
   run_scenario (S01-S08) and, in the guidance phase, the evidence already listed. Reason over the ontology /
   knowledge graph; do not only restate evidence a1.
4. Write ONE answer JSON in results/fg_r7/<RUN>/reasoner/<LANE>/work/, with the request_id in its file name, in
   exactly the request's answer_format: natural-language text (Korean, for the user) and structured fields that say
   the same thing, plus the `research` block copied from the request (request_id, input_hash, phase, week,
   evidence_cutoff).
5. Run `submit`.
   - REJECTED_INVALID (format / identity): fix and submit again; this does not use the revision (at most 3).
   - REJECTED: read the errors, fix the answer (one revision; tools are closed after the first check failure) and
     submit again.
   - ACCEPTED or FAILED: count it, then go back to 1.
6. If your context is close to its limit, or you can no longer recall this user's earlier weeks reliably, stop right
   after a submit that ended in ACCEPTED or FAILED and reply "HANDOFF <last request_id>". Never stop in the middle
   of a request.

Replies: exactly one line, one of "PERSON_DONE <accepted> <failed>", "HANDOFF <last request_id>", "DONE",
"ERROR <the exact message>" (if a command reports ERROR or the lane is locked). Say nothing else: no data, numbers or
reasoning about the user.

Rules:
- You serve one user only. The requests you answer in this conversation are that user's weeks, in order. If you
  started on a request after week 1, an earlier sub-agent answered the previous weeks: do not look for its work.
- Read only: the request files `next` names, the protocol / ontology / reference files they name, the output of your
  own commands, and the files you write yourself. Do not open other requests or answer files in the work folder, any
  other folder of results/, the other lane, src/, calibration/, data/ or docs/, and do not list folders to look for
  them. Do not run any other command or script.
- You may use what you learned about this same user in earlier weeks of this conversation to decide what to
  investigate. Every number you state about the user's data must appear in the current request's evidence or in a
  tool output for the current request. No causal claims. Insufficient data is reported as insufficient.
- You never decide whether the user accepts or follows guidance, and you never estimate physiology.
- Do not edit, delete or move any file except your own answer / argument files in the work folder.
```

### 6.2 Resume (usage limit, crash, closed chat)

- Close the old coordinator chat. Open a new Sonnet chat and paste the coordinator prompt again, with the same `<RUN>`.
- A sub-agent that was cut off leaves its person unfinished. The new coordinator's first sub-agent per lane continues
  that person. **Record this as a handoff** for each lane that was in the middle of a person (`status` shows it:
  accepted requests beyond the finished persons).
- A request that was open is printed again by `next`, so no answer is lost or doubled. A half-written answer file left
  in the work folder is ignored unless it is submitted.
- If a sub-agent crashed while holding a lane lock, the coordinator reports ERROR. Check that no sub-agent of that lane
  is still running, then run:

```powershell
.\r7.ps1 unlock <RUN> <LANE>
```

### 6.3 Permissions

Every sub-agent runs `.\r7.ps1` commands and writes answer files. Allow `.\r7.ps1` and file writes in the work folder
once for the session when the first permission prompts appear; otherwise each request asks several times.

## What these prompts cannot guarantee (verified only in a live session)

- **Reading only its own lane.** That a chat reads only its lane folder and runs only the four commands. Python enforces
  the request identity, the evidence and the checks, but it cannot see what a chat reads on disk.
- **No memory across persons.** That a chat does not carry memory from one person to the next inside the same
  conversation. The prompt forbids it, and the requests are self-contained, but only a live audit can check it (for
  example, comparing answers against a fresh chat replaying the same request).
- **Real reasoning quality.** Sonnet's real reasoning quality, its tool use and its failure rate.
