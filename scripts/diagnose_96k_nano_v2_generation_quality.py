"""CPU-only free-running generation diagnostics for the 96K Nano V2 checkpoint."""
from __future__ import annotations
import json, os, random, re, sys, tempfile
from collections import Counter
from pathlib import Path
import torch
from tqdm.auto import tqdm
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from cogitron.data.seq2seq_pairs import task_family
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.seq2seq import CogitronSeq2Seq

MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT_PATH = "experiments/96k-nano-generalization-v2/model_weights.pt"
REPORT_PATH = "diagnostics/96k-nano-generalization-v2-learning-diagnosis/generation_quality_diagnostic.json"
SAMPLE_SIZE = 64
SEED = 20261223
MAX_NEW_TOKENS = 96

def reservoir(path, n, seed):
    rng=random.Random(seed); out=[]; seen=0
    with open(path, encoding="utf-8") as f:
        for line in f:
            row=json.loads(line); p=str(row.get("prompt","")).strip(); a=str(row.get("response","")).strip()
            if not row.get("training_eligible",False) or not p or not a: continue
            seen+=1; item={"prompt":p,"response":a}
            if len(out)<n: out.append(item)
            else:
                j=rng.randrange(seen)
                if j<n: out[j]=item
    if len(out)!=n: raise RuntimeError(f"Expected {n} validation examples, got {len(out)}")
    return out,seen

def norm(s): return " ".join(s.casefold().split())

def repetition_stats(ids):
    if not ids: return {"unique_token_ratio":0.0,"repeated_bigram_ratio":0.0,"longest_same_token_run":0}
    bigrams=list(zip(ids,ids[1:])); run=longest=1
    for a,b in zip(ids,ids[1:]):
        run=run+1 if a==b else 1; longest=max(longest,run)
    return {
      "unique_token_ratio":len(set(ids))/len(ids),
      "repeated_bigram_ratio":1-len(set(bigrams))/max(1,len(bigrams)),
      "longest_same_token_run":longest
    }

@torch.inference_mode()
def run_generation(model, tokenizer, row, start_id, eos_id, pad_id, suppress_eos_steps=0):
    src_ids=tokenizer.encode(row["prompt"])[:model.max_source_length]
    src=torch.tensor([src_ids],dtype=torch.long); src_mask=torch.ones_like(src,dtype=torch.bool)
    memory,_=model.encode(src,src_mask)
    generated=[int(start_id)]; trace=[]; termination="max_length"
    for step in range(MAX_NEW_TOKENS):
        dec=torch.tensor([generated],dtype=torch.long)
        dec_mask=torch.ones_like(dec,dtype=torch.bool)
        logits,_=model.decode(dec,memory,src_mask,dec_mask)
        scores=logits[0,-1].float().clone()
        # Diagnostic-only intervention: suppress EOS for the first N decisions.
        if step < suppress_eos_steps: scores[eos_id]=torch.finfo(scores.dtype).min
        probs=torch.softmax(scores,dim=-1)
        topv,topi=torch.topk(probs,min(5,probs.numel()))
        eos_rank=1+int((scores>scores[eos_id]).sum())
        trace.append({
          "step":step,"eos_probability":float(probs[eos_id]),
          "eos_rank":eos_rank,"top_tokens":[
            {"id":int(i),"token":tokenizer.decode([int(i)]),"probability":float(v)}
            for v,i in zip(topv.tolist(),topi.tolist())],
        })
        nxt=int(scores.argmax())
        if nxt==eos_id: termination="eos"; break
        if nxt==pad_id: termination="pad"; break
        generated.append(nxt)
    answer=tokenizer.decode(generated[1:]).strip()
    return {
      "generated":answer,"generated_token_ids":generated[1:],
      "generated_tokens":len(generated)-1,"termination":termination,
      "exact_match":norm(answer)==norm(row["response"]),
      "repetition":repetition_stats(generated[1:]),
      "trace_first_8":trace[:8],
      "eos_probability_before_stop":trace[-1]["eos_probability"] if trace else None,
      "first_step_top_tokens":trace[0]["top_tokens"] if trace else [],
    }

def main():
    token=os.environ.get("HF_TOKEN")
    if not token: raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    torch.set_num_threads(max(1,min(8,os.cpu_count() or 1)))
    device=torch.device("cpu")
    tokroot=Path(snapshot_download(repo_id=MODEL_REPO,repo_type="model",
      allow_patterns=[f"{TOKENIZER_PATH}/*"],token=token))
    tokenizer=CogitronTokenizer.load(tokroot/TOKENIZER_PATH)
    eos_id,pad_id=int(tokenizer.eos_token_id),int(tokenizer.pad_token_id)
    if (tokenizer.vocab_size,eos_id,pad_id)!=(96001,0,96000):
        raise RuntimeError("Unexpected tokenizer contract")
    cp=hf_hub_download(repo_id=MODEL_REPO,repo_type="model",filename=CHECKPOINT_PATH,token=token)
    checkpoint=torch.load(cp,map_location="cpu",weights_only=False)
    if int(checkpoint.get("pad_token_id",-1))!=pad_id: raise RuntimeError("Checkpoint/tokenizer PAD mismatch")
    cfg=dict(checkpoint["model_cfg"]); cfg["pad_token_id"]=pad_id
    model=CogitronSeq2Seq(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model_state"])
    ds=hf_hub_download(repo_id=DATASET_REPO,repo_type="dataset",
      filename=f"{DATASET_DIR}/validation.jsonl",revision=DATASET_REVISION,token=token)
    rows,seen=reservoir(ds,SAMPLE_SIZE,SEED)
    results=[]
    for row in tqdm(rows,desc="V2 GENERATION DIAGNOSTIC",unit="example",file=sys.stdout):
        base=run_generation(model,tokenizer,row,int(checkpoint["decoder_start_token_id"]),eos_id,pad_id,0)
        # A small controlled probe isolates immediate EOS termination; it is not a tuned decoder.
        noearly=run_generation(model,tokenizer,row,int(checkpoint["decoder_start_token_id"]),eos_id,pad_id,2)
        results.append({
          "task_family":task_family(row["prompt"]),"prompt":row["prompt"],"reference":row["response"],
          "greedy":base,"eos_suppressed_first_2_steps":noearly
        })
    term=Counter(x["greedy"]["termination"] for x in results)
    families={}
    for fam in sorted({x["task_family"] for x in results}):
        subset=[x for x in results if x["task_family"]==fam]
        families[fam]={
          "examples":len(subset),
          "greedy_exact_matches":sum(x["greedy"]["exact_match"] for x in subset),
          "eos_terminated":sum(x["greedy"]["termination"]=="eos" for x in subset),
          "max_length_terminated":sum(x["greedy"]["termination"]=="max_length" for x in subset),
          "mean_generated_tokens":sum(x["greedy"]["generated_tokens"] for x in subset)/len(subset),
          "mean_repeated_bigram_ratio":sum(x["greedy"]["repetition"]["repeated_bigram_ratio"] for x in subset)/len(subset)
        }
    report={
      "experiment":"Cogitron 96K Nano V2 CPU free-running generation quality diagnostic",
      "github_source_commit":os.environ.get("COGITRON_AUDIT_COMMIT"),
      "checkpoint":f"{MODEL_REPO}/{CHECKPOINT_PATH}",
      "dataset_repo":DATASET_REPO,"dataset_revision":DATASET_REVISION,
      "validation_sample_size":len(rows),"validation_eligible_rows_scanned":seen,
      "sampling_seed":SEED,"device":"CPU","gpu_compute_used":False,
      "training_performed":False,"test_split_accessed":False,
      "pad_mask_restored_before_model_construction":True,
      "tokenizer_vocab_size":tokenizer.vocab_size,"eos_token_id":eos_id,"pad_token_id":pad_id,
      "generation":{"max_new_tokens":MAX_NEW_TOKENS,"decoding":"greedy argmax",
        "eos_suppression_probe":"Separate diagnostic run suppresses EOS only for first 2 decisions; not a recommended production setting."},
      "summary":{
        "greedy_exact_matches":sum(x["greedy"]["exact_match"] for x in results),
        "greedy_unique_answers":len({norm(x["greedy"]["generated"]) for x in results}),
        "greedy_termination_counts":dict(term),
        "mean_generated_tokens":sum(x["greedy"]["generated_tokens"] for x in results)/len(results),
        "mean_repeated_bigram_ratio":sum(x["greedy"]["repetition"]["repeated_bigram_ratio"] for x in results)/len(results),
        "eos_suppressed_exact_matches":sum(x["eos_suppressed_first_2_steps"]["exact_match"] for x in results),
        "eos_suppressed_termination_counts":dict(Counter(x["eos_suppressed_first_2_steps"]["termination"] for x in results))
      },
      "by_task_family":families,"examples":results,
      "limitations":["Validation-only diagnostic; no hyperparameters selected from this sample.",
        "EOS suppression is a controlled probe, not evidence that permanently delaying EOS is correct.",
        "Exact match is strict for lexical targets and does not measure semantic equivalence."]
    }
    local=Path("/tmp/cogitron_v2_generation_quality_diagnostic.json")
    local.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    HfApi(token=token).upload_file(path_or_fileobj=str(local),path_in_repo=REPORT_PATH,
      repo_id=MODEL_REPO,repo_type="model",
      commit_message="Upload CPU-only V2 free-running generation diagnostics")
    print("GENERATION_DIAGNOSTIC_COMPLETE "+json.dumps({
      "greedy_exact_matches":report["summary"]["greedy_exact_matches"],
      "greedy_unique_answers":report["summary"]["greedy_unique_answers"],
      "termination_counts":report["summary"]["greedy_termination_counts"],
      "eos_suppressed_exact_matches":report["summary"]["eos_suppressed_exact_matches"],
      "uploaded":REPORT_PATH},separators=(",",":")))

if __name__=="__main__": main()
