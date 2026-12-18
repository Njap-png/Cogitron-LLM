"""96K tokenizer and lexical-corpus utilization audit; no training or test access."""
from __future__ import annotations
import json, os, math, random, re
from pathlib import Path
from collections import Counter, defaultdict
import modal

APP = "cogitron-96k-tokenizer-data-audit"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT = "experiments/96k-nano-generalization-v3-modal-t4/best.pt"
OUTPUT = "diagnostics/96k-tokenizer-data-audit/report.json"
SEED = 20261226
VAL_MODEL_SAMPLES = 256
RESERVOIR_SIZE = 1000
app = modal.App(APP)
image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5", "numpy>=1.24", "tokenizers==0.22.1",
                 "transformers==4.57.1", "huggingface_hub==0.36.0", "datasets>=2.16")
    .env({"PYTHONPATH":"/root/src","PYTHONUNBUFFERED":"1"})
    .add_local_dir("src", remote_path="/root/src", copy=True))

def classify(prompt):
    p = prompt.casefold()
    if "synonym" in p: return "synonym"
    if "antonym" in p: return "antonym"
    if "example" in p or "sentence" in p: return "usage"
    if "what does" in p or "meaning" in p or "define" in p: return "definition"
    return "other"

def quantile(values, q):
    if not values: return 0
    v=sorted(values)
    return v[min(int((len(v)-1)*q),len(v)-1)]

def distribution(counter, vocab_size):
    total=sum(counter.values())
    ranked=counter.most_common()
    entropy=-sum((n/total)*math.log(n/total) for n in counter.values()) if total else 0.0
    return {
        "tokens":total, "unique_token_ids":len(counter),
        "vocabulary_type_coverage":len(counter)/vocab_size,
        "entropy_nats":entropy, "effective_vocabulary_exp_entropy":math.exp(entropy) if total else 0,
        "top_10_token_share":sum(n for _,n in ranked[:10])/max(total,1),
        "top_100_token_share":sum(n for _,n in ranked[:100])/max(total,1),
        "top_1000_token_share":sum(n for _,n in ranked[:1000])/max(total,1),
        "top_30_ids":[{"id":i,"count":n} for i,n in ranked[:30]],
    }

@app.function(image=image,gpu="T4",cpu=8,memory=16384,timeout=14400,
    secrets=[modal.Secret.from_dict({"HF_TOKEN":os.environ.get("HF_TOKEN","")})])
def run():
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi,hf_hub_download,snapshot_download
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq

    token=os.environ.get("HF_TOKEN")
    if not token: raise RuntimeError("HF_TOKEN missing")
    if not torch.cuda.is_available(): raise RuntimeError("Modal T4 CUDA unavailable")
    device="cuda"
    snap=Path(snapshot_download(repo_id=MODEL_REPO,repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"],token=token))
    tok=CogitronTokenizer.load(snap/TOKENIZER_PATH)
    vocab=int(tok.vocab_size); eos=int(tok.eos_token_id); pad=int(tok.pad_token_id)
    if (vocab,eos,pad)!=(96001,0,96000): raise RuntimeError("Unexpected 96K tokenizer contract")
    train_path=hf_hub_download(repo_id=DATASET_REPO,repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl",revision=REVISION,token=token)
    val_path=hf_hub_download(repo_id=DATASET_REPO,repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",revision=REVISION,token=token)
    # Reservoir of validation examples for checkpoint scoring, while counting all validation tokens.
    rng=random.Random(SEED); val_sample=[]; val_seen=0
    train_src=Counter(); train_tgt=Counter(); train_task=Counter()
    val_src=Counter(); val_tgt=Counter(); val_task=Counter()
    train_rows=val_rows=0; train_words=val_words=0
    train_src_lens=[]; train_tgt_lens=[]; val_src_lens=[]; val_tgt_lens=[]
    train_chars=train_tokens=val_chars=val_tokens=0
    progress=0
    def emit():
        print(f"AUDIT_PROGRESS current={progress} total=417611",flush=True)
    def encode(s): return tok.encode(s)
    with open(train_path,encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            if row.get("split") not in (None,"train"): raise ValueError("Non-train row in train file")
            if row.get("training_eligible") is not True: continue
            p=str(row.get("prompt","")).strip(); r=str(row.get("response","")).strip()
            if not p or not r: continue
            a=encode(p); b=encode(r)
            train_src.update(a); train_tgt.update(b); train_tgt[eos]+=1
            task=classify(p); train_task[task]+=1
            train_rows+=1; train_words+=len(re.findall(r"\b\w+\b",r,flags=re.UNICODE))
            train_src_lens.append(len(a)); train_tgt_lens.append(len(b)+1)
            train_chars+=len(p)+len(r); train_tokens+=len(a)+len(b)+1
            progress+=1
            if progress%1000==0: emit()
    with open(val_path,encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            if row.get("split") not in (None,"validation"): raise ValueError("Non-validation row in validation file")
            if row.get("training_eligible") is not True: continue
            p=str(row.get("prompt","")).strip(); r=str(row.get("response","")).strip()
            if not p or not r: continue
            a=encode(p); b=encode(r)
            val_src.update(a); val_tgt.update(b); val_tgt[eos]+=1
            val_task[classify(p)]+=1
            val_rows+=1; val_words+=len(re.findall(r"\b\w+\b",r,flags=re.UNICODE))
            val_src_lens.append(len(a)); val_tgt_lens.append(len(b)+1)
            val_chars+=len(p)+len(r); val_tokens+=len(a)+len(b)+1
            val_seen+=1
            item={"prompt":p,"response":r,"task":classify(p)}
            if len(val_sample)<RESERVOIR_SIZE: val_sample.append(item)
            else:
                j=rng.randrange(val_seen)
                if j<RESERVOIR_SIZE: val_sample[j]=item
            progress+=1
            if progress%1000==0: emit()
    if train_rows==0 or val_rows==0: raise RuntimeError("Empty eligible train/validation corpus")
    val_sample=val_sample[:VAL_MODEL_SAMPLES]
    ckpt_path=hf_hub_download(repo_id=MODEL_REPO,repo_type="model",filename=CHECKPOINT,token=token)
    ck=torch.load(ckpt_path,map_location="cpu",weights_only=False)
    if int(ck["pad_token_id"])!=pad or int(ck["eos_token_id"])!=eos:
        raise RuntimeError("Checkpoint/tokenizer special token mismatch")
    model=CogitronSeq2Seq(ck["model_cfg"]).to(device).eval()
    model.load_state_dict(ck["model_state"],strict=True)
    freq_buckets={"unseen":(0,0),"1":(1,1),"2-5":(2,5),"6-20":(6,20),
                  "21-100":(21,100),"101+":(101,float("inf"))}
    bucket_counts={k:{"tokens":0,"correct":0,"nll_sum":0.0,"types":set()} for k in freq_buckets}
    val_total=val_correct=0; val_nll=0.0
    task_eval=defaultdict(lambda:{"tokens":0,"correct":0,"nll_sum":0.0})
    examples=[]
    with torch.inference_mode():
        for i,row in enumerate(val_sample):
            src_ids=encode(row["prompt"])[:model.max_source_length]
            tgt_ids=encode(row["response"])[:model.max_target_length-1]+[eos]
            src=torch.tensor([src_ids],device=device,dtype=torch.long)
            sm=torch.ones_like(src,dtype=torch.bool)
            tgt=torch.tensor([tgt_ids],device=device,dtype=torch.long)
            dec=torch.full_like(tgt,pad); dec[:,0]=int(ck["decoder_start_token_id"])
            if tgt.size(1)>1: dec[:,1:]=tgt[:,:-1]
            dm=torch.ones_like(tgt,dtype=torch.bool)
            mem,_=model.encode(src,sm)
            logits,_=model.decode(dec,mem,sm,dm)
            logits=logits.float().squeeze(0); labels=tgt.squeeze(0)
            pred=logits.argmax(-1); losses=F.cross_entropy(logits,labels,reduction="none")
            val_total+=labels.numel(); val_correct+=int(pred.eq(labels).sum())
            val_nll+=float(losses.sum().cpu())
            te=task_eval[row["task"]]; te["tokens"]+=labels.numel()
            te["correct"]+=int(pred.eq(labels).sum()); te["nll_sum"]+=float(losses.sum().cpu())
            for tid,ok,nll in zip(labels.tolist(),pred.eq(labels).tolist(),losses.tolist()):
                fcount=train_tgt.get(int(tid),0)
                key=next(k for k,(lo,hi) in freq_buckets.items() if lo<=fcount<=hi)
                bkt=bucket_counts[key]; bkt["tokens"]+=1; bkt["correct"]+=int(ok)
                bkt["nll_sum"]+=float(nll); bkt["types"].add(int(tid))
            if i<20:
                examples.append({"task":row["task"],"prompt":row["prompt"],"reference":row["response"],
                    "teacher_forced_prediction":tok.decode(pred.tolist()).strip(),
                    "target_tokens":len(tgt_ids),"correct_tokens":int(pred.eq(labels).sum())})
            progress+=1
            emit()
    # Vocabulary row norms grouped by training-target frequency.
    emb=model.shared_embeddings.weight.detach().float().norm(dim=1).cpu()
    norm_buckets={}
    for key,(lo,hi) in freq_buckets.items():
        ids=[i for i in range(vocab) if lo<=train_tgt.get(i,0)<=hi and i!=pad]
        vals=[float(emb[i]) for i in ids]
        norm_buckets[key]={"vocabulary_types":len(ids),"mean_embedding_row_norm":sum(vals)/len(vals) if vals else 0,
            "p50_embedding_row_norm":quantile(vals,.5),"p90_embedding_row_norm":quantile(vals,.9)}
    def length_summary(xs):
        return {"mean":sum(xs)/len(xs),"p50":quantile(xs,.5),"p90":quantile(xs,.9),
                "p95":quantile(xs,.95),"p99":quantile(xs,.99),"max":max(xs)}
    def rare_summary(counter,total):
        result={}
        for threshold in (1,2,5,10,20,100):
            types=sum(1 for n in counter.values() if n<=threshold)
            tokens=sum(n for n in counter.values() if n<=threshold)
            result[f"frequency_le_{threshold}"]={"types":types,"type_share":types/max(len(counter),1),
                "token_count":tokens,"token_share":tokens/max(total,1)}
        return result
    task_train={k:{"examples":v} for k,v in train_task.items()}
    task_val={k:{"examples":v} for k,v in val_task.items()}
    report={
      "status":"completed","experiment":"96K tokenizer and lexical data utilization audit",
      "dataset_revision":REVISION,"checkpoint":CHECKPOINT,"checkpoint_step":int(ck["step"]),
      "tokenizer":{"vocab_size_including_pad":vocab,"eos_token_id":eos,"pad_token_id":pad,
          "backend":tok.backend,"training_vocab_coverage_in_target":len(train_tgt)/vocab},
      "data":{"train_eligible_examples":train_rows,"validation_eligible_examples":val_rows,
          "validation_model_sample_size":len(val_sample),"test_split_accessed":False,
          "training_performed":False,"training_split_full_corpus_audited":True},
      "train":{"prompt_tokens":distribution(train_src,vocab),"target_tokens_including_eos":distribution(train_tgt,vocab),
          "prompt_token_length":length_summary(train_src_lens),"target_token_length_including_eos":length_summary(train_tgt_lens),
          "rare_target_token_coverage":rare_summary(train_tgt,sum(train_tgt.values())),
          "task_distribution":task_train,"characters_per_combined_token":train_chars/max(train_tokens,1),
          "target_words_per_token":train_words/max(sum(train_tgt.values())-train_rows,1)},
      "validation":{"prompt_tokens":distribution(val_src,vocab),"target_tokens_including_eos":distribution(val_tgt,vocab),
          "prompt_token_length":length_summary(val_src_lens),"target_token_length_including_eos":length_summary(val_tgt_lens),
          "rare_target_token_coverage":rare_summary(val_tgt,sum(val_tgt.values())),
          "task_distribution":task_val,"characters_per_combined_token":val_chars/max(val_tokens,1)},
      "validation_checkpoint_sample":{"samples":len(val_sample),"tokens":val_total,
          "teacher_forced_token_accuracy":val_correct/max(val_total,1),"mean_nll":val_nll/max(val_total,1),
          "accuracy_by_train_target_token_frequency":{
            k:{"tokens":v["tokens"],"unique_types":len(v["types"]),
               "token_accuracy":v["correct"]/max(v["tokens"],1),"mean_nll":v["nll_sum"]/max(v["tokens"],1)}
            for k,v in bucket_counts.items()},
          "task_metrics":{k:{"tokens":v["tokens"],"token_accuracy":v["correct"]/max(v["tokens"],1),
               "mean_nll":v["nll_sum"]/max(v["tokens"],1)} for k,v in task_eval.items()},
          "embedding_row_norm_by_train_target_frequency":norm_buckets,"examples":examples},
      "notes":["Frequency counts cover every training_eligible example in the pinned train split, not just the sampled training subset used for V3.",
          "Validation corpus statistics cover all eligible validation examples; checkpoint accuracy uses a deterministic reservoir sample.",
          "No held-out test file was downloaded or read. No optimizer or training step was run."]
    }
    out=Path("/tmp/cogitron-96k-tokenizer-data-audit.json")
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    HfApi(token=token).upload_file(path_or_fileobj=str(out),path_in_repo=OUTPUT,
        repo_id=MODEL_REPO,repo_type="model",commit_message="Add 96K tokenizer data utilization audit")
    print(json.dumps({"status":"completed","checkpoint_step":report["checkpoint_step"],
        "train_examples":train_rows,"validation_examples":val_rows,
        "train_target_unique_ids":len(train_tgt),"train_target_tokens":sum(train_tgt.values()),
        "validation_sample_accuracy":report["validation_checkpoint_sample"]["teacher_forced_token_accuracy"],
        "artifact":OUTPUT,"test_split_accessed":False,"training_performed":False},indent=2),flush=True)
    return report

@app.local_entrypoint()
def main():
    if not os.environ.get("HF_TOKEN"): raise RuntimeError("Set HF_TOKEN from Colab Secrets")
    result=run.remote()
    print("TOKENIZER_DATA_AUDIT_UPLOADED",flush=True)
    print(json.dumps({"status":result["status"],"artifact":OUTPUT,
        "checkpoint_step":result["checkpoint_step"]},indent=2),flush=True)
