"""Read-only EOS, position, long-document, and corpus diagnostics."""
from __future__ import annotations
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
import yaml
from datasets import load_from_disk
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.generation_diagnostics import select_length_stratified_examples
from cogitron.generate import _load_checkpoint_model, _load_tokenizer

def ending_category(text: str) -> str:
    s=text.rstrip()
    if not s: return "empty"
    if s.endswith((".", "!", "?")): return "terminal_punctuation"
    if s.endswith(('"', "'", "”", "’")): return "closing_quote"
    return "no_terminal_punctuation"

def length_bucket(n: int) -> str:
    if n < 128: return "under_128"
    if n < 256: return "128_to_255"
    if n < 512: return "256_to_511"
    return "512_plus"

def load_rows(path: Path, column: str) -> list[dict[str, Any]]:
    if not path.exists(): raise FileNotFoundError(f"Missing dataset split: {path}")
    rows=[]
    for i,row in enumerate(load_from_disk(str(path))):
        raw=row.get(column)
        if raw is not None and str(raw).strip():
            rows.append({"row_index":i,"text":str(raw).strip()})
    if not rows: raise ValueError(f"No non-empty text rows found in {path}")
    return rows

def build_windows(rows, tokenizer, context):
    eos=tokenizer.eos_token_id; result=[]
    for row in rows:
        ids=tokenizer.encode(row["text"])
        if eos is not None: ids=ids+[eos]
        if len(ids)<2: continue
        for wi,start in enumerate(range(0,max(1,len(ids)-1),context)):
            chunk=ids[start:start+context+1]
            if len(chunk)<2: continue
            x,y=chunk[:-1],chunk[1:]
            if len(x)<context:
                pad=context-len(x); x=x+([eos if eos is not None else 0]*pad); y=y+([-100]*pad)
            result.append({"x":x[:context],"y":y[:context],"doc":row["row_index"],
                           "window":wi,"doc_tokens":len(ids),"ending":ending_category(row["text"])})
    return result

@torch.inference_mode()
def evaluate_windows(model, windows, eos_id, device, batch_size):
    context=int(model.cfg["context_length"]); pos_loss=[0.]*context; pos_n=[0]*context
    wg=defaultdict(lambda:{"loss":0.,"tokens":0,"windows":0,"docs":set()})
    lg=defaultdict(lambda:{"loss":0.,"tokens":0,"windows":0,"docs":set()})
    eos_n=non_n=eos_prob=non_prob=eos_rank=eos_top1=0
    model.eval()
    for off in range(0,len(windows),batch_size):
        batch=windows[off:off+batch_size]
        x=torch.tensor([z["x"] for z in batch],device=device)
        y=torch.tensor([z["y"] for z in batch],device=device)
        logits=model(x)
        losses=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),
                               ignore_index=-100,reduction="none").reshape_as(y)
        valid=y.ne(-100)
        sums=(losses*valid).sum(0).cpu().tolist(); counts=valid.sum(0).cpu().tolist()
        pos_loss=[a+float(b) for a,b in zip(pos_loss,sums)]
        pos_n=[a+int(b) for a,b in zip(pos_n,counts)]
        if eos_id is not None:
            probs=torch.softmax(logits.float(),dim=-1)[...,eos_id]
            ranks=1+(logits>logits[...,eos_id,None]).sum(-1)
            em=valid & y.eq(eos_id); nm=valid & y.ne(eos_id)
            eos_n+=int(em.sum()); non_n+=int(nm.sum())
            eos_prob+=float(probs[em].sum()); non_prob+=float(probs[nm].sum())
            eos_rank+=float(ranks[em].float().sum()); eos_top1+=int((em & ranks.eq(1)).sum())
        for j,z in enumerate(batch):
            mask=valid[j]; n=int(mask.sum())
            if not n: continue
            loss=float(losses[j][mask].sum())
            wkey=("first_window" if z["window"]==0 else "second_window" if z["window"]==1 else "third_or_later")
            for group,key in ((wg,wkey),(lg,length_bucket(z["doc_tokens"]))):
                group[key]["loss"]+=loss; group[key]["tokens"]+=n
                group[key]["windows"]+=1; group[key]["docs"].add(z["doc"])
    def finish(groups):
        return {k:{"loss":v["loss"]/v["tokens"],"tokens":v["tokens"],
                   "windows":v["windows"],"documents":len(v["docs"])} for k,v in sorted(groups.items())}
    total=sum(pos_n)
    return {"window_count":len(windows),"valid_target_tokens":total,
      "overall_loss":sum(pos_loss)/total,
      "loss_by_target_position":[{"position":i,"loss":pos_loss[i]/pos_n[i] if pos_n[i] else None,"tokens":pos_n[i]} for i in range(context)],
      "loss_by_document_window":finish(wg),"loss_by_document_length":finish(lg),
      "eos_prediction":None if eos_id is None else {
        "eos_target_count":eos_n,"non_eos_target_count":non_n,
        "mean_eos_probability_when_target_is_eos":eos_prob/eos_n if eos_n else None,
        "mean_eos_rank_when_target_is_eos":eos_rank/eos_n if eos_n else None,
        "eos_top1_accuracy_on_eos_targets":eos_top1/eos_n if eos_n else None,
        "mean_eos_probability_on_non_eos_targets":non_prob/non_n if non_n else None,
        "note":"Teacher-forced next-token logits; rank 1 means EOS is the top logit."}}

def corpus_summary(rows, tokenizer, count):
    lengths=[len(tokenizer.encode(r["text"]))+(tokenizer.eos_token_id is not None) for r in rows]
    s=sorted(lengths)
    q=lambda p:s[round((len(s)-1)*p)]
    endings=Counter(ending_category(r["text"]) for r in rows)
    examples=select_length_stratified_examples(rows,tokenizer,text_column="text",count=count)
    for e in examples: e["ending_category"]=ending_category(e["text"])
    return {"documents":len(rows),"token_length_with_eos":{"min":min(s),"median":q(.5),
      "mean":sum(s)/len(s),"p90":q(.9),"p95":q(.95),"p99":q(.99),"max":max(s)},
      "ending_categories":dict(endings),"examples":examples}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/tinystories-t4-context256-repaired.yaml")
    p.add_argument("--checkpoint",action="append",required=True,help="Repeat NAME=PATH.")
    p.add_argument("--output",default="reports/generation-quality-investigation/deep-diagnostics.json")
    p.add_argument("--device",default="auto"); p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--examples-per-split",type=int,default=16); a=p.parse_args()
    if a.batch_size<1 or a.examples_per_split<1: p.error("batch-size and examples-per-split must be positive")
    cfg=yaml.safe_load(Path(a.config).read_text(encoding="utf-8")); dc=cfg["data"]
    tokdir=Path(dc.get("processed_dir","data/processed"))/"tokenizer"
    tokenizer=CogitronTokenizer.load(tokdir); context=int(cfg["model"]["context_length"])
    paths={"train":Path(dc["train_path"]),"validation":Path(dc["val_path"])}
    rows={k:load_rows(v,dc.get("text_column","text")) for k,v in paths.items()}
    windows={k:build_windows(v,tokenizer,context) for k,v in rows.items()}
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    report={"purpose":"Read-only teacher-forced diagnostics; test split intentionally excluded.",
      "config":a.config,"device":str(device),
      "tokenizer":{"backend":tokenizer.backend,"vocab_size":tokenizer.vocab_size,
        "eos_token":tokenizer.eos_token,"eos_token_id":tokenizer.eos_token_id,"context_length":context},
      "corpus":{k:corpus_summary(v,tokenizer,a.examples_per_split) for k,v in rows.items()},
      "checkpoints":{},"limitations":[
        "Position loss is diagnostic, not proof of an architecture defect.",
        "Teacher-forced EOS metrics do not alone explain free-running generation.",
        "Punctuation categories are surface heuristics, not semantic quality scores.",
        "Test data is not accessed."]}
    for item in a.checkpoint:
        if "=" not in item: p.error(f"checkpoint must use NAME=PATH: {item}")
        name,path=item.split("=",1); cp=Path(path)
        if not name or not cp.is_file(): raise FileNotFoundError(f"Missing checkpoint: {item}")
        model=_load_checkpoint_model(cp,device).eval(); tok=_load_tokenizer(tokdir,model)
        if int(model.cfg["context_length"])!=context or tok.eos_token_id!=tokenizer.eos_token_id:
            raise ValueError(f"{name}: checkpoint context/tokenizer mismatch")
        payload=torch.load(cp,map_location="cpu",weights_only=False); step=payload.get("step") if isinstance(payload,dict) else None
        del payload
        splits={k:evaluate_windows(model,v,tokenizer.eos_token_id,device,a.batch_size) for k,v in windows.items()}
        report["checkpoints"][name]={"path":path,"step":step,"splits":splits}
        del model
        if device.type=="cuda": torch.cuda.empty_cache()
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"report":str(out),"device":str(device),"context":context,
      "splits":{k:{"documents":len(rows[k]),"windows":len(windows[k])} for k in rows},
      "checkpoints":list(report["checkpoints"]),"test_split_used":False},indent=2))
if __name__=="__main__": main()
