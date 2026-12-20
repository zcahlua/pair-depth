"""Only the two pinned vocabulary blocks. No pickle instruction is executed."""
import hashlib
import io
from pathlib import Path
import pickletools
from server.archive import physical, digest_record, loads
from server.symbolic import require

CHECKPOINT = "e82cdff19ac1285755d4667ba6bc78e802053add8de6661eee0ba5323e44bcbe"
TRAIN = "56ea34c374912a6ae62e938993517f6bb50878af6a8aa23535801dc930174527"
NATIVE = "4d0413ebb205b64673d89c864073af84d26f0db1d3322171b278f7fdc758600b"
ALIAS = "8cdc9b5110b24548e40a915e00c2ff4a8d4811acdf7909a80658be424f0f60b7"
INDICES = [37,42,51,56,70,75,99,116,127]


def table(ops, head, size, a, b, c, d, e, f):
    vals = lambda lo,hi: [(k,v) for loc,k,v in ops if lo < loc < hi]
    data = vals(a,b)
    p,g,t,u,n = "LONG_BINPUT","LONG_BINGET","TUPLE2","BINUNICODE","BININT1"
    cursor, families, refs, labels = 0, {}, [], []
    for j in range(size):
        fam = (("Change Atom" if j < 7 else "Attaching LG") if head=="atom"
               else ("Delete Bond" if j==0 else "Change Bond"))
        if fam not in families:
            require(data[cursor]==(u,fam) and data[cursor+1][0]==p, "family")
            families[fam] = data[cursor+1][1]
            cursor += 2
        else:
            require(data[cursor]==(g,families[fam]),"unknown family reference")
            cursor += 1
        if fam == "Attaching LG":
            require([k for k,v in data[cursor:cursor+4]]==[u,p,t,p], "LG literal")
            arg = data[cursor][1]
            require(type(arg) is str and arg,"empty label")
            cursor += 4
        else:
            sc = "NONE" if fam=="Delete Bond" else n
            require([k for k,v in data[cursor:cursor+6]]==[sc,sc,t,p,t,p],"parameters")
            arg = [v for k,v in data[cursor:cursor+2]]
            cursor += 6
        labels.append([fam,arg])
        refs.append(data[cursor-1][1])
    require(len(data)==cursor and len(set(refs))==len(set(map(digest_record,labels)))==size,"list")
    require(vals(c,d)==[item for j,x in enumerate(refs) for item in ((g,x),(n,j))],"forward index")
    require(vals(e,f)==[item for j,x in enumerate(refs) for item in ((n,j),(g,x))],"reverse index")
    return labels


def verified_table(root,compat,training):
    w = root/"inputs/epoch_123.pt"
    if not w.is_file():
        cfg = loads(physical(compat/"configs/p1.server.json").read_bytes())
        w = Path(cfg["inputs_dir"])/"epoch_123.pt"
    require(root in w.parents and "test" not in str(w).lower() and
            physical(w).stat().st_size == 4994217,"checkpoint location")
    with w.open("rb") as src:
        prefix = src.read(11204)
        h = hashlib.sha256(prefix)
        for chunk in iter(lambda:src.read(262144),b""):
            h.update(chunk)
    require(h.hexdigest()==CHECKPOINT,"checkpoint pin")
    raw = io.BytesIO(prefix)
    for end in (15,21,137,11204):
        ops = [(pos,op.name,v) for op,v,pos in pickletools.genops(raw)]
        require(raw.tell()==end,"legacy stream boundary")
    marks = {pos:(k,v) for pos,k,v in ops}
    for pos,key in ((3428,"atom_vocab"),(3491,"elem_list"),(8693,"elem_to_idx"),
                    (9786,"idx_to_elem"),(10881,"bond_vocab")):
        require(marks[pos]==("BINUNICODE",key),"vocabulary location")
    for pos,key in ((10920,268),(11089,576),(11144,578)):
        require(marks[pos]==("LONG_BINGET",key),"bond field reference")
    for pos in (3516,8720,9813,10931,11100,11155):
        require(marks[pos][0]=="MARK","start token")
    require([v for pos,k,v in ops if pos>=3428 and k=="LONG_BINPUT"]==list(range(264,600)),"memo")
    atom = table(ops,"atom",152,3516,8692,8720,9785,9813,10878)
    bond = table(ops,"bond",6,10931,11088,11100,11143,11155,11198)
    result = dict(atom=atom,bond=bond)
    changes = [[k,a,b] for k,(a,b) in enumerate(zip(training["atom"],atom)) if a!=b]
    require([q[0] for q in changes]==INDICES and training["bond"]==bond and
            len(training["atom"])==152 and digest_record(result)==NATIVE and
            digest_record(changes)==ALIAS,"static vocabulary identities")
    return result
