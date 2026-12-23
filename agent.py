"""A small, supervised next-action language model. All SQLite data is synthetic."""
import argparse, json, os, random, re, sqlite3, statistics, time
from pathlib import Path
import sentry_sdk as sdk
import torch
from torch import nn

HOME = Path(__file__).resolve().parent
ACTIONS = ["gross", "net", "orders", "inspect", "gross_v2", "net_v2", "stop"]
QUESTIONS = [
    ("How much gross revenue did we book?", 0, 17500),
    ("Sales before refunds please", 0, 17500),
    ("What is the net after refunds?", 1, 14700),
    ("Revenue after returns", 1, 14700),
    ("Count the orders today", 2, 4),
    ("How many purchases were placed?", 2, 4),
]
SQL = ["SELECT SUM(amount) FROM sales", "SELECT SUM(amount-refund) FROM sales",
       "SELECT COUNT(*) FROM sales", "PRAGMA table_info(sales)",
       "SELECT SUM(gross_cents) FROM sales", "SELECT SUM(gross_cents-refund) FROM sales"]
MODEL = "shift-gru-24"
def tokens(s):
    return re.findall(r"[a-z_]+", s.lower())

def train():
    torch.set_num_threads(1)
    torch.manual_seed(14)
    pairs = []
    for i, phrases in enumerate([["gross", "gross revenue", "gross sales", "sales before refunds", "before returns", "before refunds"],
                                 ["net revenue", "net", "net after refunds", "after returns", "after refunds", "net sales"],
                                 ["count orders", "how many orders", "number of purchases", "orders", "how many purchases", "purchases"]]):
        for phrase in phrases:
            for form in ["show {}", "find {} today", "what is the {}", "{} please", "calculate {}", "how much {} yesterday", "{}"]:
                q = form.format(phrase)
                pairs.append((q+" start", i))
                pairs.append((q+" ok", 6))
                pairs.append((q+" missing_column", 3))
                pairs.append((q+" schema gross_cents refund", [4,5,2][i]))
    vocab = {v:i+2 for i,v in enumerate(sorted(set(w for prompt,_ in pairs for w in tokens(prompt))))}
    def encode(prompt):
        return [vocab[w] for w in tokens(prompt) if w in vocab]
    net = nn.Sequential(nn.Embedding(len(vocab)+2,16,padding_idx=0), nn.GRU(16,24,batch_first=True))
    head = nn.Linear(24,len(ACTIONS))
    def logits(batch):
        width = max(map(len,batch))
        x = torch.tensor([[0]*(width-len(row))+row for row in batch])
        return head(net(x)[1][-1])
    opt = torch.optim.Adam([*net.parameters(),*head.parameters()],lr=.032)
    x = [encode(p) for p,_ in pairs]
    y = torch.tensor([a for _,a in pairs])
    for _ in range(125):
        loss = nn.functional.cross_entropy(logits(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    @torch.inference_mode()
    def choose(prompt):
        ids = encode(prompt)
        return int(logits([ids]).argmax()), len(ids)
    return choose

def span(op, name, **fields):
    return sdk.start_span(name=op+" "+name, attributes={"sentry.op":"gen_ai."+op,
        "gen_ai.operation.name":op, "gen_ai.provider.name":"local", **fields})

def run(model, question, expected, version, repair):
    db = sqlite3.connect(":memory:")
    column = "amount" if version==1 else "gross_cents"
    db.execute(f"CREATE TABLE sales ({column} INTEGER,refund INTEGER)")
    db.executemany("INSERT INTO sales VALUES (?,?)", [(6000,0),(4200,1300),(5800,0),(1500,1500)])
    db.execute("PRAGMA query_only=ON")
    events = []
    answer = None
    state = "start"
    name = "repair" if repair else "blind_retry"
    start = time.perf_counter()
    with span("invoke_agent","SchemaShift",**{"gen_ai.agent.name":"SchemaShift","experiment.policy":name,
                "experiment.schema":version,"experiment.question":question}) as root:
        for step in range(4):
            prompt = question+" "+state
            with span("chat",MODEL,**{"gen_ai.request.model":MODEL,"gen_ai.response.model":MODEL}) as call:
                action, size = model(prompt)
                call.set_attributes({"gen_ai.usage.input_tokens":size,"gen_ai.usage.output_tokens":1,
                    "gen_ai.usage.total_tokens":size+1,"experiment.action":ACTIONS[action],"experiment.state":state})
            if action==6:
                break
            event = {"action":ACTIONS[action],"input":size,"output":1,"sql":SQL[action]}
            with span("execute_tool",ACTIONS[action],**{"gen_ai.tool.name":ACTIONS[action],
                    "gen_ai.tool.type":"function","experiment.sql":SQL[action]}) as tool:
                try:
                    rows = db.execute(SQL[action]).fetchall()
                    if action==3:
                        names = [r[1] for r in rows]
                        state = "schema "+" ".join(names)
                        event["result"] = ", ".join(names)
                    else:
                        answer = rows[0][0]
                        event["result"] = answer
                except sqlite3.OperationalError as exc:
                    if "no such column" not in str(exc):
                        raise
                    event["error"] = str(exc)
                    state = "missing_column" if repair else "start"
                    tool.set_attribute("error.type","MissingColumn")
                    tool.set_attribute("experiment.failed",True)
                    tool.status = "error"
            events.append(event)
            if answer is not None:
                break
        root.set_attributes({"experiment.correct":answer==expected,"experiment.calls":len(events)})
        trace = str(root.trace_id)
    elapsed = round((time.perf_counter()-start)*1000,3)
    db.close()
    return dict(question=question,schema=version,policy=name,answer=answer,expected=expected,
        correct=answer==expected,events=events,ms=elapsed,trace=trace,
        tokens=sum(e['input']+e['output'] for e in events))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--send",action="store_true",help="Send a single 24-run experiment to your Sentry project")
    ap.add_argument("--repeat",type=int,default=1)
    args=ap.parse_args()
    if not 1<=args.repeat<=100 or (args.send and args.repeat!=1):
        ap.error("Use 1–100 local rounds or one live round.")
    if args.send and not os.getenv("SENTRY_DSN"):
        ap.error("Set SENTRY_DSN in your environment first.")
    from sentry_sdk.transport import Transport
    counts = {}
    class Local(Transport):
        def capture_envelope(self,envelope):
            for item in envelope.items:
                k = item.headers.get("type")
                counts[k] = counts.get(k,0)+1
                for entry in item.payload.json['items']:
                    op=entry['name'].split()[0]
                    counts[op]=counts.get(op,0)+1
    settings = dict(traces_sample_rate=1.,default_integrations=False,
        auto_enabling_integrations=False,environment="synthetic-lab",release="schemashift@1",server_name="local-demo")
    if args.send:
        sdk.init(os.environ["SENTRY_DSN"], **settings)
    else:
        sdk.init("https://offline@localhost/1",transport=Local(), **settings)
    model=train()
    jobs=[(q,e,v,r) for q,_,e in QUESTIONS for v in (1,2) for r in (False,True)]*args.repeat
    random.Random(92).shuffle(jobs)
    results=[run(model,*j) for j in jobs]
    sdk.flush(timeout=12)
    for v in (1,2):
        for p in ("blind_retry","repair"):
            a=[x for x in results if x["schema"]==v and x["policy"]==p]
            print(v,p,"correct",sum(x["correct"] for x in a),"/",len(a),"calls",sum(len(x["events"]) for x in a),
                "tokens",sum(x["tokens"] for x in a),"median ms",round(statistics.median(x["ms"] for x in a),3))
    if not args.send:
        print("Captured locally only",counts)
    for x in results:
        if not x["correct"]:
            print(x["question"],x["policy"],[e["action"] for e in x["events"]])
    (HOME/("live.json" if args.send else "local.json")).write_text(json.dumps(results,indent=2))
    assert all(x["correct"] for x in results if x["policy"]=="repair")
    assert all(x["correct"] for x in results if x["schema"]==1)
    assert all(len(x["events"])==3 for x in results if x["policy"]=="repair" and x["schema"]==2 and x["expected"]!=4)
    if not args.send:
        assert counts.get("invoke_agent")==len(results)
        assert counts.get("chat")==counts.get("execute_tool")==sum(len(x["events"]) for x in results)
if __name__=="__main__":
    main()



