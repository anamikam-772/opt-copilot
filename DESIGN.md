# OPT Copilot: Design

## 1. User story

This semester has been stressful. We are both doing our master's and looking for full-time jobs. There is also new OPT news almost every day, and a lot of it is scary. Some of it is real, like the new final rule and the proposed $70,000 fee. Some of it is just a rumor in a group chat. We used to panic first and check the sources later. We felt there should be a better way to track our dates and look up the rules, so we built this.

As an F-1 student on OPT, I want to know how many unemployment days I have used and what I need to report, so I don't lose my status by accident.

As an international student who heard about a new OPT rule, I want to know if it is actually in effect, so I don't decide things based on a rumor.

We both start OPT in December. After the EAD starts, we get 90 unemployment days (150 total with STEM). Any change has to be reported within 10 days.

It works if:
- I confirm my EAD and job dates, and then I see days used, days left and my deadlines.
- Nothing is counted until I confirm it.
- Every rule answer cites an official source and says if the rule is in effect, final but not effective yet, or only proposed.
- The agent says "the sources don't answer this" when they don't. It does not guess.

## 2. Design

```
message -> Router -+- timeline update -> Extractor -> confirm card -> timeline (Firestore)
                   +- rule question  -> hybrid search -> Reranker -> Generator <-> Critic -> answer
                   +- status check   -> status engine (code) -> summary
```

All model calls use Gemini 3.5 Flash on Vertex AI with structured (Pydantic) output.

- **Router:** decides what the message is. It also rewrites the question into 2-3 searches in official wording, so "volunteer" becomes "unpaid employment".
- **Extractor:** finds dates in the message and suggests timeline updates. Nothing is saved until the student clicks Confirm.
- **Status engine:** plain Python, no model. It counts days and deadlines using the rules in 8 CFR 214.2(f).
- **Rule questions:** hybrid search (BM25 + embeddings) finds 14 passages and a reranker keeps the best 6. The generator answers with citations. A critic and some code checks review the answer. It can revise up to 2 times.

The data is 1,053 chunks from 9 official sources (eCFR, Federal Register, USCIS, SEVP, Columbia ISSO). Each chunk is tagged as in effect, final or proposed. Each student's timeline and last 20 messages are saved in Firestore.

## 3. Evaluation

We have 50 tests that run on every push. They don't call a model, so they are fast and free. They cover the status engine, ingestion, retrieval and the agent flow.

In one test, a proposed rule is written like it is already law. The critic misses it, but the code check catches it.

We also tried three real questions on the deployed app. They are in the README.

With more time, we would collect real student questions from the Columbia ISSO FAQ and Reddit. Then we would check if the right source shows up in the top 6.

## 4. Token cost

| Task | Model calls | Tokens |
|---|---|---|
| Add timeline dates | 2 | ~2,100 |
| "How many days left?" | 1 | ~1,400 |
| Rule question | 4 | 10,000-13,000 |
| Rule question, one revision | 6 | ~22,000 |

A rule question costs about 2 to 5 cents. Adding dates costs less than a cent. A student who asks 20 questions a month costs well under $1.

## 5. Metrics

If many students used it, we would track:
- How often the critic passes an answer on the first try
- Which questions our sources can't answer
- How often students reject the dates we extract
- Response time and cost per user

## 6. Risks

- **Parsing.** In the regulation, "(i)" can be a letter or a roman numeral. Our first build got this wrong and dropped the 90-day rule. Now the build fails if a section is missing.
- **Blocked pages.** federalregister.gov gave us a "Request Access" page and we saved it as rule text. We switched to govinfo.gov.
- **Legal wording.** "Can I volunteer?" found nothing because the rule says "unpaid employment". The router fixes this now.
- **Speed.** One answer took 92 seconds because the generator added side notes it couldn't support. We told it to answer only the question, and it took 23 seconds.
- **The critic.** It didn't always catch a proposed rule written as law. That is why we added the code checks.
