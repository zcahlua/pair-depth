"""Only aggregate release. Never publish the per-block partition ledgers."""
import csv
import io
import zipfile
from server import archive as a
from server.symbolic import require
from storage import atomic,private_dir
import reduce


def matrix(packs,pilot):
    out={}
    for task,d in packs.items():
        for cohort in ("all","matched","anomaly","unseen_product"):
            v=reduce.report(d,task,cohort,pilot)
            if v is not None:
                out[task+"/"+cohort]=v
    return out


def csv_bytes(rows):
    s=io.StringIO(newline="")
    w=csv.writer(s,lineterminator="\n")
    for row in rows:
        w.writerow(["NA" if t is None else t for t in row])
    return s.getvalue().encode("utf-8")


def files(packs,meta,pilot):
    table=matrix(packs,pilot)
    scope="PILOT_64_ONLY" if pilot else "FULL_FROZEN"
    intro=dict(status=scope,version=meta["version"],protocol=meta["protocol"],package=meta["package"],
               panels=table,conditional_copy=True,model_execution=False,training=False,
               accuracy_change=None,score_bound=None,
               note="Single-parent exact observations only. Not a learned gain or test estimate.")
    e1=[["scope","rule","states","eligible_edges","exact","all_edge_domain_fraction",
         "exact_per_eligible","two_round_abstentions","recovery_fraction_after_abstention"]]
    e2=[["scope","key","initial_tied","tied2","increment","depth3","depth_later","paid1","paid2",
         "increment_per_tied","depth3_per_increment","paid_per_increment"]]
    e3=[["scope","comparison","relative_to","n_reactions","misses","splits","trace_gaps",
         "uncertified","uncertified_misses","upper_pp","n_gold_states",
         "reduction_nats_from_previous","cumulative_nats_from_B"]]
    detail=[["scope","unit","metric","count"]]
    report=["# Graph2Edits 配对深度离线核验", "",
            "**范围**　"+scope+"。按已封存的真实轨迹进行结构诊断。没有训练、推理或重新生成候选。","",
            "## 真实候选", "",
            "| 面板 | 反应 | 完整状态 | 旧平局对 | 两轮新增 | 三轮可追上 | 更深可追上 | 需配对 1 / 2 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in table.items():
        m=r["E2"]["native"]
        report.append(f'| {name} | {r["n"]} | {r["scope"].get("states",0)} | {m["tied2"]} | '
                      f'{m["increment"]} | {m["depth3"]} | {m["depth_later"]} | {m["paid1"]} / {m["paid2"]} |')
        for rule,s in r["E1"].items():
            e1.append((name,rule,s.get("states",0),s.get("eligible",0),s.get("exact",0),
                       s["domain_fraction"],s["exact_fraction"],s.get("after_two_abstain"),
                       s["recovery_after_abstention"]))
        for key,v in r["E2"].items():
            e2.append([name,key]+[v[x] for x in e2[0][2:]])
        for stage,t in (r["E3"]["copy_upper"] or {}).items():
            e3.append([name,stage,"B",r["n"],t["misses"],t["split"],t["trace_gap"],
                       t["uncertified"],t["uncertified_misses"],t["upper_pp"],None,None,None])
        for stage,t in (r["E3"]["reference_floor"] or {}).items():
            e3.append([name,stage,t["relative_to"],r["n"],None,None,None,None,None,None,
                       t["n"],t["delta_nats"],t["cumulative_from_B_nats"]])
        for group,values in sorted(r["counters"].items()):
            detail.extend((name,group,x,n) for x,n in sorted(values.items()))
    report.extend(["","表中为原生键口径，每个状态的一对位点只计一次。FREE 只对完整轨迹报告结构分布；缺失轨迹的反应始终保留在搜索分母内。不同子集相互重叠，不得相加。",
                   "","## E1 与 E3","",
                   "E1.csv 的分母是各定理域内的边出现次数。它检验完整元组恢复，不能证明样本中所有边都需要配对。",
                   "参考轨迹的 nats 一栏是理想同分限制逐级下降的量；FREE 的上界均相对同一旧分块 B。两种量不可互换。",""])
    b=table["free_valid/all"]["E3"]["copy_upper"]
    for key,item in b.items():
        bound="NA（仅试跑）" if pilot else f'{item["upper_pp"]:.6f} 个百分点'
        report.append(f'- {key} 对 B 的复制条件，有 {item["uncertified_misses"]} 条基线漏失未获证，'
                      f'分母为 {item["n"]}，条件上界为 {bound}。')
    report.extend(["","仅对旧块内重分质量、正子块内保持比例、零位固定、其余动作复制、输入与并列处理相同的干预成立。"
                   "没有测量重训收益。空分母为 NA。详细定义见协议。"])
    return {"summary.json":a.canonical(intro)+b"\n","E1.csv":csv_bytes(e1),
            "E2.csv":csv_bytes(e2),"E3.csv":csv_bytes(e3),"counts.csv":csv_bytes(detail),
            "REPORT.md":("\n".join(report)+"\n").encode("utf-8"),
            "receipt.json":a.canonical(meta)+b"\n"}


def publish(root,packs,meta,pilot):
    folder=root/("pilot_public" if pilot else "public")
    private_dir(folder)
    data=files(packs,meta,pilot)
    # No arbitrary files, external commands or per-case data enter this archive.
    manifest="".join(a.sha(content)+"  "+name+"\n" for name,content in sorted(data.items())).encode()
    data["SHA256SUMS"]=manifest
    data["COMPLETE"]=(a.sha(manifest)+"  SHA256SUMS\n").encode()
    for name,payload in data.items():
        atomic(folder/name,payload)
    require({f.name for f in folder.iterdir() if not f.name.startswith('partial_')}==set(data),
            "extra files in publication directory")
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name,payload in sorted(data.items()):
            z.writestr(zipfile.ZipInfo(name,(2026,12,20,0,0,0)),payload,
                       compress_type=zipfile.ZIP_DEFLATED)
    raw=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        require(set(z.namelist())==set(data) and z.testzip() is None and
                all(z.read(x)==data[x] for x in data),"return artifact")
    target="PILOT_ONLY.zip" if pilot else "E123_RESULTS.zip"
    h=atomic(root/target,raw)
    atomic(root/(target+".sha256"),(h+"  "+target+"\n").encode())
    return h
