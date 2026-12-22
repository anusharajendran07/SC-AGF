# IntelliFusionGuard (SC-AGF v2.0) — Simple Product Guide

## 1. What is IntelliFusionGuard?
**IntelliFusionGuard** is a smart safety tool that checks text messages (SMS) and tells you if they are **real** or a **scam** ("smishing" — phishing over SMS).

You can paste a message, upload a list of messages, or drop a phone screenshot. Everything runs **locally on your computer**—your messages and screenshots are never sent to any outside cloud service.

---

## 2. What problem does it solve?
Scammers send fake SMS messages pretending to be banks, delivery companies (like FedEx or DHL), or government offices. They try to trick you into:
- Clicking a fake link
- Sharing an OTP, PIN, or password
- Paying a small "delivery" or "customs" fee
- Calling a fake support number

Simple keyword filters miss polite or disguised scams ("Hey friend, pay $2.50 to release your parcel"), and sometimes trigger false alarms on normal messages ("Your OTP is 305812. Do not share it."). IntelliFusionGuard combines **AI + security rules** to catch tricks while explaining *why* a message looks risky.

---

## 3. How does it work? (SC-AGF in plain English)
Inside the app is a two-part engine called **SC-AGF** (*Signal-Conditioned Adaptive Gating Fusion*):

1. **Text Stream (AI Brain):** A trained language model (`microsoft/deberta-v3-xsmall`) reads the full sentence to understand its meaning and tone.
2. **Signal Stream (Smart Checklist):** A fast rule engine checks for real danger signs—links, phone numbers, money requests, OTP/password requests, threats, urgency, fake reassurance ("this is NOT a scam"), sarcasm, and brand mismatches.
3. **Fusion Gate (Balance Control):** Combines both streams into one calibrated risk score (`0%` to `100%`).
4. **Conflict Safety Net:** If the AI brain gives a low score *but* the checklist or link checker sees a serious danger sign (for example, a message that mentions **FedEx** while linking to a strange site like `c7dvr.info`), the app does **not** show "Safe". It warns you with **Needs Review**.

---

## 4. What do the 3 verdicts mean?

| Verdict | Color | Meaning | What you should do |
| --- | --- | --- | --- |
| **Likely Smishing** | Red | The combined score crossed the alert threshold (`65%`). | Do not click links, reply, or share codes. Delete or block the sender. |
| **Needs Review · Conflict** | Amber | The AI score was low, **but** danger signs, a risk playbook, or a brand-link mismatch fired (often due to OCR typos or disguised wording). | Treat it carefully. Open the official app or website yourself instead of trusting the SMS. |
| **Looks Legitimate** | Green | Neither the AI brain nor the safety rules found high-risk scam cues. | Still stay careful if the sender is unknown. |

---

## 5. Main features inside the app

### Inspector (Check one message)
- **Analyze message:** Gives the risk gauge, verdict, **Text Stream vs Signal Stream** comparison bars, and **Fusion Gate** balance.
- **Cues & Playbook:** Highlights risky words inside the message and matches the scam type (like *Delivery / Customs Fee Lure*, *Credential / OTP Harvesting*, or *False Reassurance Trap*) with practical safety steps.
- **Link Forensics:** Inspects every URL without clicking it. Flags fake lookalike brands (like `amaz0n-verify.xyz`), raw IP links, shortened URLs, punycode tricks, risky endings (`.xyz`, `.top`, etc.), and **brand-vs-link mismatches** (e.g., text says `FedEx`, link goes to `c7dvr.info`).
- **Word Attribution:** Removes one word at a time to show which words pushed the risk score up or down.
- **Counterfactual:** Shows the smallest edit that would flip the verdict (for example, removing `"pay"`).
- **Red-Team (Attack test):** Tests whether small scammer tricks (like changing spacing or adding polite words) fool the model.
- **Screenshot OCR:** Drop a PNG, JPEG, or WEBP screenshot of an SMS. A built-in local OCR tool (`RapidOCR`) reads the text directly on your computer—no internet upload.
- **Report:** Lets signed-in users flag a wrong answer for human review.

### Batch & Radar (Check many messages & spot waves)
- Paste many SMS messages (one per line), upload a `.csv`/`.txt` file, or drop a screenshot.
- Shows a summary (`Scanned`, `Flagged Smishing`, `Needs Review`, `Campaign Clusters`) and lets you download a CSV report.
- **Smishing Campaign Radar:** Groups similar scam messages into waves by hiding changing parts (like URLs, numbers, and amounts) to reveal repeating scam templates. You can remove individual clusters or clear the whole radar.

### Results (How well the AI is doing)
- **Model Comparison Radar:** Visual spider chart comparing all saved model runs side by side.
- **Confusion Matrix Heatmap:** Shows exact right/wrong counts (`TP`, `FP`, `FN`, `TN`) with a toggle between **Test** (`580` messages) and **D_edge** (`60` tricky test messages).
- **Edge-Case Charts:** Toggle between **Gradient Bars** and **CI Lollipop** views with interactive hover tooltips and clickable model filter pills.
- **Robustness Heatmap:** Shows how well the model resists simple wording edits (adding `"lol"`, `"have a nice day"`, `"Hey you!"`, lowercase, etc.).

### History & Keys
- **Check History:** View, search, export (JSON), or delete your past checks. By default, only a SHA-256 privacy hash is stored unless you turn on the save-text toggle.
- **Webhook API Keys:** Create or revoke `X-API-Key` tokens so other apps or bots can scan messages automatically via `POST /api/v1/webhook/scan`.

### Review Queue (For reviewers/admins)
- Lets trusted reviewers approve, reject, or mark user-reported mistakes before using them to improve future models.

---

## 6. Privacy & Safety
- **100% Local Processing:** Text scoring, screenshot OCR, link checks, and history storage all run on your own machine.
- **Zero-Click Link Checks:** Link forensics does **not** visit phishing websites or run their JavaScript.
- **Safe Accounts:** Passwords are hashed with `scrypt`, forms are protected with CSRF tokens, and API keys are hashed before saving.

---

## 7. Honest Current Limitations
To stay transparent, here is what the current trained model (`gated_xsmall_s42`) is **good at** and where it still **needs improvement**:
- **Strong on standard English SMS (`v2` test set, 580 messages):** `85.2%` F1 score, `99.2%` ROC-AUC, and **`0` false alarms on 483 normal ham messages**.
- **Struggles on tricky disguised wording:** The current lightweight English-only model (trained on CPU) can miss **reassuring scams** (*"This is not a scam..."*) and **Hinglish/multilingual scams**—though the safety checklist and conflict warning help flag them.
- **Screenshot OCR glitches:** Very narrow phone screenshots can glue words together (`waitingforyoutoset`) or include phone bar text (`AT&T`, `2:19PM`, `Text Message`). Trimming extra bar text and adding spaces improves accuracy.
- **Small model resistance to attack tricks:** On adversarial wording edits in Red-Team tests, stronger training (using a larger multilingual model like `mDeBERTa-v3-base` on a GPU with more real-world modern SMS data) will make detection much tougher.

---

## 8. Quick Start
1. Open **`http://127.0.0.1:8000`** in your browser while the local server is running.
2. Sign in or create a local account.
3. Click any sample chip in **Inspector**, paste your own SMS, or drop a screenshot.
4. Click **Analyze message** (or press `Ctrl + Enter`).
5. Explore **Cues & Playbook**, **Links**, **Attribution**, **Counterfactual**, and **Red-Team**.
