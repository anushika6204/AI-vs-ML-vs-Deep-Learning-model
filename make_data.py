"""Seeded synthetic data: 600 support messages (billing 180, bug 180, how-to 240)."""
import random, pandas as pd
R = random.Random(42)
OPEN = ["", "", "hi, ", "hello team, ", "hey ", "urgent: ", "quick one - ", "so "]
CLOSE = ["", "", " thanks", " please help", " asap", " since yesterday", " any ideas?", " cheers"]
T = {
 "billing": (["i was charged twice for {o}","please refund {o}","my invoice for {o} looks wrong","why did my card get billed for {o}",
   "money left my account for {o} but i never ordered it","the price on {o} is higher than quoted","can i get my money back for {o}",
   "payment for {o} was declined","i need a receipt for {o}","you took funds for {o} after i cancelled","how do i update the card used for {o}",
   "the discount was not applied to {o}"], ["the pro plan","my subscription","the annual license","last month","the team seats","the addon","my renewal"]),
 "bug": (["the app crashes when i open {o}","i get an error on {o}","{o} is broken","{o} just spins forever","nothing happens when i click {o}",
   "{o} shows a blank screen","{o} stopped working after the update","getting a 500 from {o}","{o} keeps logging me out","my changes vanish on {o}",
   "how do i fix the freeze on {o}","{o} displays the wrong totals"], ["the dashboard","the export button","the login page","the mobile app","the search bar","the billing page","file upload"]),
 "how-to": (["how do i {o}","how to {o}?","where can i {o}","is there a tutorial to {o}","what are the steps to {o}","can you show me how i would {o}",
   "i want to {o}, where do i start","is it possible to {o}","need guidance to {o}","looking for docs on how to {o}","help me {o}","any way to {o}"],
   ["invite a teammate","export my data","change my password","download past invoices","set up two factor login","rename a project","turn off emails","connect the api"])}
def noise(s):
    if R.random() < .25:
        i = R.randrange(1, len(s)-1); s = s[:i] + s[i+1] + s[i] + s[i+2:]
    return s
rows, seen = [], set()
for label, n in [("billing",180),("bug",180),("how-to",240)]:
    c = 0
    while c < n:
        tpl, slots = T[label]
        s = noise(R.choice(OPEN) + R.choice(tpl).format(o=R.choice(slots)) + R.choice(CLOSE))
        if s not in seen:
            seen.add(s); rows.append((s,label)); c += 1
pd.DataFrame(rows, columns=["text","label"]).to_csv("messages.csv", index=False)
