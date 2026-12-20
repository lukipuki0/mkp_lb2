---
name: academic-cover-letter
description: "Trigger: cover letter, cover leter, journal submission letter, carta de presentación para revista, carta de envío. Draft or revise cover letters for research manuscripts."
license: Apache-2.0
metadata:
  author: gentleman-programming
  version: "1.0"
---

## Activation Contract

Use for journal manuscript submissions. Do not use for job applications, reviewer responses, or recommendation letters.

## Hard Rules

- Read the manuscript and the supplied model. Verify the venue, article type, and current author instructions. Copy the model's structure and formatting, not its claims, dates, or signature.
- Use only manuscript-supported details. Name the comparator for a reported result; retain material limits. Do not claim novelty, superiority, or causation beyond the evidence.
- Verify the corresponding author and required declarations; verify the submission date if it will appear. Never invent or certify missing facts. Do not submit or send the letter.

## Decision Gates

| Situation | Action |
| --- | --- |
| No reference letter | Use the Mathematics model below. If the user names another letter, match its paragraph roles and style instead. Follow the target journal's requirements first in either case. |
| A required fact is missing | Ask all necessary questions together and wait before drafting. Do not ask for facts already supported by the manuscript or journal instructions. |
| No language override | Draft in Spanish for review. Translate the reviewed version into English after the user approves it, preserving facts, paragraph structure, and emphasis. |
| Editing a shared document | Change only the requested letter; verify the saved text, paragraph styles, and bold runs without touching other letters. |

## Execution Steps

1. For the Mathematics model, put the journal and submission date on separate lines, then add the salutation.
2. Write one paragraph each for the submission (exact title and article type), problem and method, evaluation and key findings, journal or section fit, and required declarations. Explain fit through the contribution, not by repeating the title or application.
3. Add a short thank-you, sign-off, and verified corresponding author's signature. For the Mathematics model, use justified paragraphs, Arial 11, and 1.15 line spacing. Bold only the manuscript title. Keep the letter to one page where practical.

## Output Contract

Return grouped questions if facts are missing; otherwise return a paste-ready letter for the current language stage. If editing a document, link the updated section and report what was verified.

## References

- [Academic writing rules](../antislop-academic-writing/SKILL.md)
