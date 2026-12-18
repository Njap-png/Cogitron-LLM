"""Validation-only V3 learning diagnosis: source conditioning, teacher forcing and generation."""
from __future__ import annotations
import json, os, random, math
from pathlib import Path
from collections import Counter
import modal
import torch
import torch.nn.functional as F

APP = "cogitron-v3-learning-diagnosis"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT = "experiments/96k-nano-generalization-v3-modal-t4/best.pt"
OUTPUT = "diagnostics/v3-learning-diagnosis/report.json"
SEED = 20261225
RESERVOIR = 1000
SAMPLES = 64
app = modal.App(APP)
image = (modal.Image.debian_slim(python_version="3.11")
 .pip_install("torch>=2.5", "numpy>=1.24", "tokenizers==0.22.1",
              "transformers==4.57.1", "huggingface_hub==0.36.0", "datasets>=2.16")
 .env({"PYTHONPATH":"/root/src","PYTHONUNBUFFERED":"1"})
 .add_local_dir("src", remote_path="/root/src", copy=True))

def sample_validation(path):
    rng=random.Random(SEED); chosen=[]; seen=0
    with open(path,encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            if row.get("split") != "validation": raise ValueError("Non-validation row in validation file")
            if row.get("training_eligible") is not True: continue
            p=str(row.get("prompt","")).strip(); r=str(row.get("response","")).strip()
            if not p or not r: continue
            seen+=1; item={"prompt":p,"response":r}
            if len(chosen)<RESERVOIR: chosen.append(item)
            else:
                j=rng.randrange(seen)
                if j<RESERVOIR: chosen[j]=item
    if len(chosen)!=RESERVOIR: raise RuntimeError(f"Expected {RESERVOIR}, got {len(chosen)}")
    return chosen[:SAMPLES]

def norm(s): return " ".join(s.casefold().split())
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def safe_float(x): return float(x.detach().float().cpu().item())

@app.function(image=image,gpu="T4",cpu=8,memory=16384,timeout=7200,
 secrets=[modal.Secret.from_dict({"HF_TOKEN":os.environ.get("HF_TOKEN","")})])
def run():
    from huggingface_hub import HfApi,hf_hub_download,snapshot_download
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq
    token=os.environ.get("HF_TOKEN")
    if not token: raise RuntimeError("HF_TOKEN missing")
    if not torch.cuda.is_available(): raise RuntimeError("T4 CUDA unavailable")
    device="cuda"
    root=Path(snapshot_download(repo_id=MODEL_REPO,repo_type="model",
       allow_patterns=[f"{TOKENIZER_PATH}/*"],token=token))
    tok=CogitronTokenizer.load(root/TOKENIZER_PATH)
    if int(tok.eos_token_id)!=0 or int(tok.pad_token_id)!=96000 or tok.vocab_size!=96001:
        raise RuntimeError("Tokenizer contract mismatch")
    val=hf_hub_download(repo_id=DATASET_REPO,repo_type="dataset",
       filename=f"{DATASET_DIR}/validation.jsonl",revision=REVISION,token=token)
    rows=sample_validation(val)
    ckpt_path=hf_hub_download(repo_id=MODEL_REPO,repo_type="model",filename=CHECKPOINT,token=token)
    ck=torch.load(ckpt_path,map_location="cpu",weights_only=False)
    if int(ck["pad_token_id"])!=int(tok.pad_token_id) or int(ck["eos_token_id"])!=int(tok.eos_token_id):
        raise RuntimeError("Checkpoint/tokenizer special token mismatch")
    model=CogitronSeq2Seq(ck["model_cfg"]).to(device).eval()
    model.load_state_dict(ck["model_state"],strict=True)
    pad=int(tok.pad_token_id); eos=int(tok.eos_token_id)
    rows_data=[]
    for row in rows:
        src=tok.encode(row["prompt"])[:model.max_source_length]
        tgt=tok.encode(row["response"])[:model.max_target_length-1]+[eos]
        if src and tgt: rows_data.append((row,src,tgt))
    if len(rows_data)!=SAMPLES: raise RuntimeError("Unexpected empty tokenized example")
    per=[]; encoder_vectors=[]; target_token_counts=Counter(); lengths=[]
    tf_correct=tf_total=0; tf_nll=0.0; zero_nll=shuffle_nll=0.0
    zero_correct=shuffle_correct=0; ablation_total=0
    memory_effects=[]; source_effects=[]; greedy_exact=0; greedy_f1=[]
    def word_f1(a,b):
        aa=norm(a).split(); bb=norm(b).split()
        if not aa or not bb: return float(aa==bb)
        c=sum((Counter(aa)&Counter(bb)).values())
        pr=c/len(aa); rc=c/len(bb)
        return 2*pr*rc/max(pr+rc,1e-12)
    with torch.inference_mode():
      for i,(row,src_ids,tgt_ids) in enumerate(rows_data):
        src=torch.tensor([src_ids],device=device,dtype=torch.long)
        sm=torch.ones_like(src,dtype=torch.bool)
        tgt=torch.tensor([tgt_ids],device=device,dtype=torch.long)
        dec=torch.full_like(tgt,pad); dec[:,0]=int(ck["decoder_start_token_id"])
        if tgt.size(1)>1: dec[:,1:]=tgt[:,:-1]
        dm=torch.ones_like(tgt,dtype=torch.bool)
        mem,_=model.encode(src,sm)
        logits,_=model.decode(dec,mem,sm,dm)
        flat=logits.float().squeeze(0)
        labels=tgt.squeeze(0)
        pred=flat.argmax(-1)
        nll=F.cross_entropy(flat,labels,reduction="none")
        tf_correct+=int(pred.eq(labels).sum()); tf_total+=labels.numel(); tf_nll+=safe_float(nll.sum())
        encoder_vectors.append(mem.mean(dim=1).squeeze(0).float().cpu())
        for tid in tgt_ids: target_token_counts[int(tid)]+=1
        lengths.append(len(tgt_ids))
        # Source ablations use identical decoder prefixes and labels.
        zero_mem=torch.zeros_like(mem)
        zlog,_=model.decode(dec,zero_mem,sm,dm)
        zero_logits=zlog.float().squeeze(0)
        zero_nll+=safe_float(F.cross_entropy(zero_logits,labels,reduction="sum"))
        zero_correct+=int(zero_logits.argmax(-1).eq(labels).sum())
        ablation_total+=labels.numel()
        # Deterministically swap in a different prompt's encoder memory.
        j=(i+1)%len(rows_data)
        other_src=torch.tensor([rows_data[j][1]],device=device,dtype=torch.long)
        other_mask=torch.ones_like(other_src,dtype=torch.bool)
        other_mem,_=model.encode(other_src,other_mask)
        sl,_=model.decode(dec,other_mem,other_mask,dm)
        sl=sl.float().squeeze(0)
        shuffle_nll+=safe_float(F.cross_entropy(sl,labels,reduction="sum"))
        shuffle_correct+=int(sl.argmax(-1).eq(labels).sum())
        # Logit distribution shift at each correct target prefix.
        base_logp=F.log_softmax(flat,dim=-1)
        zero_logp=F.log_softmax(zero_logits,dim=-1)
        swap_logp=F.log_softmax(sl,dim=-1)
        p=base_logp.exp()
        kl_zero=(p*(base_logp-zero_logp)).sum(-1).mean()
        kl_swap=(p*(base_logp-swap_logp)).sum(-1).mean()
        memory_effects.append(safe_float(kl_zero))
        source_effects.append(safe_float(kl_swap))
        # Free-running greedy decode, recomputing decoder over prefix.
        generated=[int(ck["decoder_start_token_id"])]; term="max_length"
        for _ in range(min(96,model.max_target_length)):
            did=torch.tensor([generated],device=device,dtype=torch.long)
            dmask=torch.ones_like(did,dtype=torch.bool)
            gl,_=model.decode(did,mem,sm,dmask)
            nxt=int(gl[0,-1].float().argmax())
            if nxt==eos: term="eos"; break
            if nxt==pad: term="pad"; break
            generated.append(nxt)
        gen_ids=generated[1:]
        gen_text=tok.decode(gen_ids).strip()
        ref=row["response"]
        exact=norm(gen_text)==norm(ref)
        greedy_exact+=int(exact); greedy_f1.append(word_f1(gen_text,ref))
        per.append({"prompt":row["prompt"],"reference":ref,"teacher_forced_prediction":tok.decode(pred.tolist()).strip(),
          "greedy_generation":gen_text,"greedy_termination":term,"target_tokens":len(tgt_ids),
          "teacher_forced_correct_tokens":int(pred.eq(labels).sum()),"teacher_forced_tokens":labels.numel(),
          "teacher_forced_nll":safe_float(nll.mean()),"zero_memory_nll":safe_float(F.cross_entropy(zero_logits,labels)),
          "swapped_memory_nll":safe_float(F.cross_entropy(sl,labels)),
          "kl_correct_vs_zero_memory":safe_float(kl_zero),"kl_correct_vs_swapped_memory":safe_float(kl_swap),
          "greedy_exact_match":exact})
        print(f"DIAG_PROGRESS sample={i+1} total={SAMPLES}",flush=True)
    # Pairwise cosine similarity of pooled encoder representations.
    vec=torch.stack(encoder_vectors)
    unit=F.normalize(vec,dim=-1)
    sim=unit@unit.T
    upper=sim[torch.triu(torch.ones_like(sim,dtype=torch.bool),diagonal=1)]
    distinct_cos=upper.tolist()
    # Prompt token and response token coverage / length summary.
    source_lens=[len(x[1]) for x in rows_data]
    report={
      "status":"completed","experiment":"Cogitron V3 validation-only learning diagnosis",
      "checkpoint":CHECKPOINT,"checkpoint_step":int(ck["step"]),
      "dataset_revision":REVISION,"validation_seed":SEED,"reservoir_size":RESERVOIR,
      "sample_size":len(rows_data),"test_split_accessed":False,"training_performed":False,
      "tokenizer":{"vocab_size":tok.vocab_size,"eos_token_id":eos,"pad_token_id":pad},
      "model_config":ck["model_cfg"],"checkpoint_validation_metrics":ck.get("metrics",{}),
      "teacher_forced":{"tokens":tf_total,"token_accuracy":tf_correct/max(tf_total,1),
        "mean_nll":tf_nll/max(tf_total,1),"zero_memory_token_accuracy":zero_correct/max(ablation_total,1),
        "zero_memory_mean_nll":zero_nll/max(ablation_total,1),
        "swapped_memory_token_accuracy":shuffle_correct/max(ablation_total,1),
        "swapped_memory_mean_nll":shuffle_nll/max(ablation_total,1)},
      "source_conditioning":{"mean_kl_correct_vs_zero_memory":mean(memory_effects),
        "mean_kl_correct_vs_swapped_memory":mean(source_effects),
        "mean_pairwise_encoder_pooled_cosine":mean(distinct_cos),
        "encoder_pooled_cosine_min":min(distinct_cos),"encoder_pooled_cosine_max":max(distinct_cos)},
      "lengths":{"source_mean":mean(source_lens),"source_min":min(source_lens),"source_max":max(source_lens),
        "target_mean":mean(lengths),"target_min":min(lengths),"target_max":max(lengths)},
      "target_token_distribution":{"unique_token_ids":len(target_token_counts),
        "top_30_token_ids":[{"id":k,"count":v} for k,v in target_token_counts.most_common(30)],
        "eos_count":target_token_counts.get(eos,0),"pad_count":target_token_counts.get(pad,0)},
      "free_running":{"greedy_exact_matches":greedy_exact,"exact_match_rate":greedy_exact/len(per),
        "mean_word_f1":mean(greedy_f1),"termination_counts":dict(Counter(x["greedy_termination"] for x in per))},
      "examples":per}
    out=Path("/tmp/cogitron-v3-learning-diagnosis.json")
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    HfApi(token=token).upload_file(path_or_fileobj=str(out),path_in_repo=OUTPUT,
      repo_id=MODEL_REPO,repo_type="model",commit_message="Add V3 validation-only learning diagnosis")
    print(json.dumps({"status":"completed","checkpoint_step":report["checkpoint_step"],
      "teacher_forced":report["teacher_forced"],"source_conditioning":report["source_conditioning"],
      "free_running":report["free_running"],"test_split_accessed":False,"artifact":OUTPUT},indent=2),flush=True)
    return report

@app.local_entrypoint()
def main():
    if not os.environ.get("HF_TOKEN"): raise RuntimeError("Set HF_TOKEN from Colab Secrets")
    result=run.remote()
    print("V3_LEARNING_DIAGNOSIS_UPLOADED",flush=True)
    print(json.dumps({"status":result["status"],"artifact":OUTPUT,"checkpoint_step":result["checkpoint_step"]},indent=2),flush=True)
