# Portfolio Tracking, Demat vs SoA Mode, and XIRR

## Statement of Account (SoA) vs Demat Mode
FundDesk holds your mutual fund units in **Statement of Account (SoA / non-demat)** form directly with each AMC's RTA (CAMS or KFintech):
- **SoA Advantages**: Zero annual demat AMC charges, instant redemption support on eligible liquid funds, and direct RTA access via myCAMS / KFinKart.
- **Demat Mode**: Units sit in your CDSL/NSDL demat account alongside stocks; pledges for F&O margin are easier, though demat maintenance charges and DP transaction fees may apply.

You can import external SoA folios into FundDesk using **Track External Funds** via PAN + OTP CAS fetch.

## Understanding XIRR vs Absolute Return
- **Absolute Return** shows total percentage gain/loss `((Current Value - Invested) / Invested) * 100`, ignoring how long the money was invested. It is misleading for multi-year SIPs.
- **XIRR (Extended Internal Rate of Return)** is the annualized rate of return that accounts for the **exact date and size of every SIP, lump-sum purchase, switch, and redemption**. For SIPs running for more than 1 year, XIRR is the standard metric to evaluate portfolio performance.
- For investments held for **less than 1 year**, SEBI guidelines recommend viewing **absolute returns** rather than annualized XIRR, because short-term annualization exaggerates minor market swings.
