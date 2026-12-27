# LinkedIn post copy: Vantage video

Before posting, confirm two things (neither could be checked from the local repo):

1. `github.com/vishnunarayanvenugopal/Vantage` opens for a signed-out visitor. If the repo is private, either make it public or change the last narration line and the end card.
2. The repo has no `LICENSE` file. The copy below does not call it open source. Keep it that way unless a licence is added.

Upload `out/vantage_linkedin_4x5_1080x1350.mp4` as native video (not a link), attach `out/vantage_linkedin.srt` as captions, and use the suggested title.

---

## Video title (LinkedIn "title" field)

I built my own personal AI agent. Here's the architecture.

## Post

Everyone is building AI agents for work. I built one for my own life.

It's called Vantage, and the whole system runs on one rule:

Code knows shapes. Data knows subjects.

The runtime only understands generic things: a table, a field, a goal, a formula, a chart block. Everything about me (what I track, my targets, my formulas, my dashboards) is stored data that I approved with a single "yes".

The design decisions I'd defend in any review:

→ The model proposes data. Never code, never SQL.
→ The model never does arithmetic that reaches the screen. A deterministic engine parses each stored formula and computes the number.
→ Every turn, the model declares what it did: read, staged, or saved. The server compares that claim with the real tool trace. If they disagree, the reply is sent back. There is a line in the code I'm fond of: "Chat is not the table."
→ The model runs in a subprocess with an allow-listed environment, so database credentials never reach it.
→ Each workspace sits behind Postgres row-level security. Stored secrets are encrypted with AES-256-GCM.
→ Not everything needs a model. The nightly audit runs deterministic rules first, then one small model call, and only flags things for me to approve. The morning brief uses no model at all.
→ The rule is a test, not a guideline. Put a subject word like "calorie" in the generic engine and the suite fails. The same rule file binds the coding agents that work in the repo with me.

Stack: Node 22, strict TypeScript, PostgreSQL 16, Vertex AI, one small VM. About fifty tools, 379 reusable chart blocks, 150+ test files.

It's a personal project and it has gaps. They're written down in the repo, right next to the rule.

My takeaway: a personal agent isn't a chatbot with your data. It's a system you can read, test, and own.

Repo: https://github.com/vishnunarayanvenugopal/Vantage

What is the one thing your own agent should never be allowed to do?

P.S. The narration is my own voice, cloned and synthesized locally. Visuals: Google Flow and Google Vids, assembled with FFmpeg. Music: "Signal To Noise" by Scott Buckley, CC BY 4.0.

#AIAgents #PersonalAI #AgenticAI #SoftwareArchitecture #TypeScript #PostgreSQL #LLM #BuildInPublic

---

## Shorter variant (about 600 characters, for a repost or the teaser cut)

Everyone is building AI agents for work. I built one for my own life.

One rule runs the whole thing: code knows shapes, data knows subjects.

The model can only propose data. A deterministic engine does the math. And every turn, the server checks what the model claims it did against the real tool trace.

"Chat is not the table."

Architecture walkthrough in the video. Repo: https://github.com/vishnunarayanvenugopal/Vantage

#AIAgents #PersonalAI #SoftwareArchitecture #BuildInPublic

---

## First comment (optional)

Rules file the agents and I both work under: governance/data-driven-design.md in the repo. The "Known gaps" table at the bottom is the honest part.
