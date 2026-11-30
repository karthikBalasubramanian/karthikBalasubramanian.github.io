---
trigger: model_decision
description: Run a clarity, coherence, readability, and grounding editorial check after every blog edit in _posts/ or _drafts/
---

# Blog Editorial Rule (Clarity, Coherence & Readability)

Whenever you create or edit a blog post in `_posts/` or `_drafts/` in this repository, run a dedicated editorial check **before finishing the turn**:

1. **Clarity & Jargon Discipline**
   - Write for a curious learner building intuition from first principles.
   - Avoid stacking unexplained acronyms or advanced terms the post hasn't introduced yet. Introduce concepts in plain English first, and only use shorthand after defining it.
   - Keep formulas concrete and tied immediately to what they mean physically.

2. **Coherence & Continuity**
   - Verify smooth transitions between sections, tables, and figures—remove repeated points or redundant summaries.
   - Check that numbers, units, and hardware specs are consistent across the entire post and with earlier parts of the same series.

3. **Readability & Authentic Voice**
   - Match Karthik's natural, curious, peer-to-peer learner voice.
   - **Show, don't tell:** never state the intended tone literally in the prose (e.g., avoid meta-commentary like *"here are notes I'd share with a friend"*), and avoid hype or "eureka" claims.
   - Prefer crisp paragraphs, scannable bullets, and clean tables that fit without horizontal overflow.

4. **Strict Grounding**
   - Never state an expected or theoretical profiler/benchmark result as if it were measured. Verify claims against actual benchmark logs, `.ncu-rep` reports, or official hardware specs.
   - Do not include Git branch names in visible link text (clean links only).
