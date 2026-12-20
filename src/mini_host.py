"""A synthetic end-to-end serialization check. No chemistry, model, account or service."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip
import unittest

from server import archive as a, bridge, structure
import inputs as I
import replay
import storage
import reduce
import pipeline
import release
import second_pass


VOCAB=dict(bond=[["Change Bond",[i,0]] for i in range(6)],
           atom=[["Change Atom",[i,0]] for i in range(152)])


class Stub:
    def __init__(self,allow=True):
        self.allow=allow
    def start(self,product):
        return 0
    def mapped(self,v):
        return "toy"+str(v)
    def read(self,v):
        return [(1,),(1,),(1,)],[(0,1,"a"),(1,2,"a")],(1,2,3)
    def advance(self,mol,edit,site):
        return (bridge.Transition(1) if self.allow else
                bridge.Transition(None,False,"edit","ValueError"))
    def truth(self,r):
        return frozenset([r])
    def select(self,scores,k):
        return tuple(sorted(range(len(scores)),key=lambda i:-scores[i])[:k])
    def terminal_record(self,*args):
        return "toy-goal",0,None


def sample(train=False):
    split="train" if train else "valid"
    rid=f"uspto_50k@{a.COMMIT}:{split}:1"
    ref=dict(split=split,product="toy",reactants="toy-goal",edits=[VOCAB["bond"][0],"Terminate"],
             edits_atom=[[1,2]],reaction_id=rid,source_row=1,n_edits=2,overlong=False,oov=False,
             cluster_id=a.sha(b"toy"))
    row={k:ref[k] for k in I.KEYS}
    row.update(product_key="toy",replayable=True,reference_set_match=True)
    if not train:
        row.update(top1=1,first_error=None)
    steps=[]
    for i,(g,maps,pairs,key) in enumerate(bridge.reference_frames(Stub(),ref)):
        head="bond" if not i else "stop"
        prior=dict(step=i+1,head=head,label=None if i else 0,
                   gold_site=None if i else 0,bond_maps=pairs,atom_maps=list(maps),
                   atom_colors=list(g.c),history=list(g.history),state_key=key,candidates=[])
        if not i:
            flags=structure.legacy_flags(g,structure.fresh_layers(g),*g.bonds)
            prior["candidates"]=[dict(flags,before=key,executable=True,equivalent=True,
                                      image=[2,1,0],site=1,map_pair=[2,3])]
        steps.append(prior)
    case=dict(row=row,steps=steps)
    return ref,case,deepcopy(case)


def proposals(ref):
    p=0.25
    final=dict(steps=1,edits=["Terminate"],edits_atom=[],edits_prob=[p],prob=p,
               final_smi="toy-goal")
    outcome=dict(reaction_id=ref["reaction_id"],cluster_id=ref["cluster_id"],run_id=a.RUN,
                 model="Bpub",done=True,seed=None,reference_set_match=True,first_correct_rank=1,
                 paths=[final],top1=1,top3=1,top5=1,top10=1,invalid=0,returned=1,duplicates=0,
                 duplicate_rate=0.0,failure_reason=None,truncated=False,replayable=True,
                 search_stats=dict(expanded=1,candidates=10,returned=1,unfinished=0,rejected=9,
                                   pruned=0,attachment_fallbacks=0,replay_attachment_fallbacks=0))
    history_key=a.history_key("toy",[],[])
    rows=[]
    for j in range(10):
        stop=j==0
        site=(j-1)//6
        action="Terminate" if stop else VOCAB["bond"][(j-1)%6]
        value=p if stop else (101-j*5)/1000
        rows.append(dict(reaction_id=ref["reaction_id"],run_id=a.RUN,step=1,parent_id=0,
                  parent_order=1,path_id=j+1,topk_rank=j+1,flat_idx=468 if stop else j-1,
                  history_key=history_key,action=action,edit_atom=[] if stop else [site+1,site+2],
                  raw_prob=value,step_prob=round(value,4),score=round(value,4),
                  selected_before_validation=True,legal=stop,finished=stop,retained=stop,
                  retained_rank=1 if stop else None,pruned_at_step=None,
                  failure_reason=None if stop else "edit",exception_type=None if stop else "ValueError",
                  attachment_fallback=False,replay_attachment_fallbacks=0,
                  final_rank=1 if stop else None,final_set_key="toy-goal" if stop else None))
    return outcome,True,rows


def bind_files(root,ref,prior,audit):
    def save(f,x):
        raw=x if isinstance(x,bytes) else a.canonical(x)
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open("xb") as dest:
            dest.write(raw)
        return a.sha(raw)
    outcome,_,beam=proposals(ref)
    traces=[]
    for i,s in enumerate(prior["steps"]):
        tr={k:s[k] for k in ("state_key","step","atom_maps","bond_maps","gold_site")}
        traces.append(dict(tr,run_id=a.RUN,reaction_id=ref["reaction_id"],scored=True,
                 width=469,gold_head=s["head"],gold_label=s["label"],gold_edit=ref["edits"][i],
                 edit_atom=None if i else [1,2],history_indices=[0,1,2] if i else [None]*3,
                 prefix_hash=a.history_key("toy",ref["edits"][:i],ref["edits_atom"][:i])))
    payload=dict(outcome=outcome,reference=traces,beam=beam)
    datum=dict(index=0,reaction_id=ref["reaction_id"],run_id=a.RUN,payload=payload)
    audit["streams"]={}
    for name,rows in (("outcomes",[outcome]),("reference",traces),("beam",beam)):
        audit["streams"][name]=dict(n=len(rows),sha256=a.sha(b"".join(a.canonical(r)+b"\n" for r in rows)))
    h=save(I.part_name(0),dict(case=datum,sha256=a.digest_record(datum)))
    meta=dict(a_index={},p_index={},p_identity="testP",a_identity="testA",part_hash=[h])
    outer=dict(reference=ref,product_key="toy")
    def line(obj):
        return a.canonical(obj)+b"\n"
    x,y,u,v=I.segments("ref_valid",0)
    name="references/valid.jsonl"
    meta["a_index"][name]=save(I.J/name,line(outer))
    meta["p_index"][y]=save(I.Q/y,gzip.compress(line(prior)))
    meta["a_index"][v]=save(I.J/v,gzip.compress(line(audit)))
    meta["p_index"][x]=save(I.Q/x,dict(key=dict(run="testP",split="valid",index=0,
                      length=1,records=a.digest_record([ref])),rows=1,sha256=meta["p_index"][y]))
    meta["a_index"][u]=save(I.J/u,dict(identity=dict(job="testA",split="valid",index=0,
                  rows=1,source_sha256=a.digest_record([outer])),count=1,sha256=meta["a_index"][v]))
    return meta


class MicroHost(unittest.TestCase):
    def test_full_replay_and_gaps(self):
        ref,p,q=sample()
        data=proposals(ref)
        row=replay.observe_case("free_valid",(0,ref,p,q,data),Stub(False),VOCAB,VOCAB)
        self.assertIsNone(row["failure"])
        self.assertEqual(len(row["frames"]),1)
        self.assertEqual(second_pass.check(row["frames"][0]),1)
        data[-1][5]["parent_id"]=44
        bad=replay.observe_case("free_valid",(0,ref,p,q,data),Stub(False),VOCAB,VOCAB)
        self.assertIsNotNone(bad["failure"])
        self.assertEqual(bad["frames"],[])
        bad["hit"]=False
        tally=reduce.assemble([bad],"free_valid",0)
        reduce.check_totals(tally,"free_valid",1)
        doc=reduce.report(tally,"free_valid","all")
        self.assertEqual(doc["E3"]["copy_upper"]["C2"]["upper_pp"],100)
        self.assertIsNone(doc["E2"]["native"]["increment_per_tied"])
        self.assertEqual(doc["increment_incidence"]["missing_parent_count"],1)

    def test_reference_and_labels(self):
        for training in (False,True):
            ref,p,q=sample(training)
            if not training:
                q["row"].update(first_error="bond_site",top1=0,first_step=1,pred_site=1,
                                predicted_label_matches=False,pred_map=[2,3])
            task="ref_train" if training else "ref_valid"
            row=replay.observe_case(task,(0,ref,p,q,None),Stub(),VOCAB,None)
            tab=reduce.assemble([row],task,0)
            reduce.check_totals(tab,task,1)
            self.assertEqual(tab["all/REF"]["pairs"],1)
            if not training:
                self.assertEqual(tab["all/WRONG_other"]["pairs"],1)
            q["steps"][0]["candidates"][0]["before"]="damage"
            with self.assertRaises(ValueError):
                replay.observe_case(task,(0,ref,p,q,None),Stub(),VOCAB,None)

    def test_private_block_resume_and_report(self):
        with TemporaryDirectory() as loc:
            root=Path(loc).resolve()
            with patch.object(pipeline.host,"check_limits",return_value=None), \
                 patch.multiple(I,V=root/"v",Q=root/"p",J=root/"a",blocks=lambda task:(1,)):
                bound=bind_files(root,*sample())
                base=dict(package="toy",protocol="sim",version="demo")
                pipeline.initialize(root,base)
                packs={}
                for t in ("ref_valid","free_valid"):
                    with patch.object(pipeline.host,"prepare",return_value=(Stub(t=="ref_valid"),VOCAB)):
                        pipeline.execution(root,bound,VOCAB,t,"toy",0,1,pilot=True)
                    # Reenter with a backend that cannot be initialized.
                    with patch.object(pipeline.host,"prepare",side_effect=AssertionError("recomputed")):
                        pipeline.execution(root,bound,VOCAB,t,"toy",0,1,pilot=True)
                    sid=I.source_id(bound,t,0)
                    values,items,h=storage.load(root,t,0,"toy",sid)
                    second_pass.check(items[0]["frames"][0])
                    packs[t]=values
                    with self.assertRaises(ValueError):
                        storage.load(root,t,0,"changed",sid)
                    with self.assertRaises(ValueError):
                        storage.load(root,t,0,"toy","wrong")
                with self.assertRaises(ValueError):
                    reduce.historical(packs,True)
                saved=release.publish(root,packs,base,True)
                self.assertEqual(saved,release.publish(root,packs,base,True))
                self.assertEqual(saved,a.digest_file(root/"PILOT_ONLY.zip"))
                self.assertNotIn("toy-goal",(root/"pilot_public/summary.json").read_text())
                with self.assertRaises(ValueError):
                    storage.write_json(root/"identity.json",{"different":1})

    def test_anomaly_and_forced_unknown(self):
        ref,p,q=sample()
        for item in (p,q):
            item["row"]["reference_set_match"]=False
        row=replay.observe_case("ref_valid",(0,ref,p,q,None),Stub(),VOCAB,None)
        tall=reduce.assemble([row],"ref_valid",0)
        reduce.check_totals(tall,"ref_valid",1)
        self.assertEqual(tall["anomaly/reactions"]["n"],1)
        self.assertIsNone(reduce.report(tall,"ref_valid","matched"))
        self.assertEqual(reduce.report(tall,"ref_valid","anomaly")["E3"]
                         ["reference_floor"]["C2"]["cumulative_from_B_nats"],0)
        with patch.object(replay.observe,"geometry",return_value=None):
            other=replay.observe_case("ref_valid",(0,ref,p,q,None),Stub(),VOCAB,None)
        census=reduce.assemble([other],"ref_valid",0)
        unknown=reduce.report(census,"ref_valid","all")
        self.assertIsNone(unknown["E1"]["S8"]["exact_fraction"])
        self.assertEqual(census["all/domain/unknown"]["states"],1)

    def test_tampering_and_missing_inputs(self):
        self.assertRaises(ValueError,storage.unseal,b'{"data":{}, "sha":"bad"}')
        self.assertRaises(ValueError,a.loads,b'{"n":1,"n":2}')
        self.assertRaises(ValueError,I.expand,gzip.compress(b"{}\n{}\n"),1)
        self.assertRaises(ValueError,I.expand,gzip.compress(b"{}\n"),2)
        self.assertRaises(ValueError,I.signatures,b"bogus  part\n")
        self.assertRaises(ValueError,I.segments,"ref_train",625)
        with TemporaryDirectory() as loc:
            root=Path(loc).resolve()
            target=root/"only"
            target.symlink_to(root/"not_here")
            self.assertRaises(ValueError,storage.atomic,target,b"")
            self.assertFalse((root/"not_here").exists())

    def test_nontrivial_secondary_reducer(self):
        ref,p,q=sample()
        data=proposals(ref)
        row=replay.observe_case("free_valid",(0,ref,p,q,data),Stub(False),VOCAB,VOCAB)
        frame=row["frames"][0]
        for k in ("W","F","P"):
            with self.subTest(field=k):
                fake=deepcopy(frame)
                fake["u"][k][0]=[0,1]
                self.assertRaises(ValueError,second_pass.check,fake)
        damaged=deepcopy(row)
        damaged["frames"][0]["dec"]["S8"]-=1
        self.assertRaises(ValueError,reduce.assemble,[damaged],"free_valid",0)
        good=reduce.assemble([row],"free_valid",0)
        good["all/copy/C2"]["uncertified_misses"]=1
        self.assertRaises(ValueError,reduce.check_totals,good,"free_valid",1)

    def test_mixed_beta_and_gamma(self):
        # A0 = {a},{bc}, C = {ab},{c}. Pair (a,c) is
        # separated by A0 but not by the common coarsening.
        from partitions import coarsen
        self.assertEqual(coarsen([0,1,1],[0,0,1]),[0,0,0])
        self.assertEqual(coarsen([0,1,2],[0,0,1]),[0,0,1])

    def test_stopped_before_real_data(self):
        self.assertRaises(ValueError,I.split_of,"other")
        self.assertRaises(ValueError,I.part_name,-1)
        self.assertRaises(ValueError,I.part_name,4998)
        self.assertEqual(I.blocks("ref_train")[-1],49)
        self.assertEqual(I.blocks("ref_valid")[-1],6)
