"""Package current local data and checkpoints; never uploads or edits inputs."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    results=[]
    for branch in ("Phishing_Enrichment", "Voice"):
        paths=sorted(p for p in (root/branch/"data").rglob("*") if p.is_file()
                     and p.name != ".DS_Store" and not p.name.startswith("._"))
        assert paths and not any(p.is_symlink() for p in paths)
        target=args.out/f"{branch}_final.zip"
        entries=[]
        with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for i,p in enumerate(paths,1):
                name=p.relative_to(root).as_posix()
                sha=hashlib.sha256()
                with p.open("rb") as src,z.open(name,"w",force_zip64=True) as dst:
                    while block:=src.read(1024*1024):
                        sha.update(block);dst.write(block)
                entries.append(dict(path=name,bytes=p.stat().st_size,sha256=sha.hexdigest()))
                if i%1000==0:
                    print(branch,i,"/",len(paths),flush=True)
            s=io.StringIO()
            w=csv.DictWriter(s,fieldnames=["path","bytes","sha256"]);w.writeheader();w.writerows(entries)
            z.writestr("MANIFEST.csv",s.getvalue())
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            assert len(z.infolist()) == len(paths)+1
        digest=hashlib.sha256()
        with target.open("rb") as f:
            while block:=f.read(1024*1024):
                digest.update(block)
        results.append(dict(archive=target.name,files=len(paths),bytes=target.stat().st_size,
                            sha256=digest.hexdigest(),crc_check="passed"))
        print("VERIFIED",target,flush=True)
    (args.out/"archives.json").write_text(json.dumps(results,indent=2)+"\n")
    print("FINISHED",flush=True)

if __name__=="__main__":
    main()
