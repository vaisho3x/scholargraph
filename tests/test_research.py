import json
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from backend.main import app
from backend.research import research

DEMO=json.loads((Path(__file__).resolve().parents[1]/"web/demo.json").read_text())
class TestScholarGraph(unittest.TestCase):
    def test_research_citations(self):
        r=research("What limitations remain in spiking learning?",DEMO,"gaps")
        self.assertTrue(r["bullets"])
        self.assertEqual(r["attempts"],2)
        evidence={e["id"]:e for e in r["evidence"]}
        for b in r["bullets"]:
            self.assertIn(b["quote"],evidence[b["source_id"]]["text"])
        self.assertIn("Verify",[t["node"] for t in r["trace"]])
    def test_no_unrelated_evidence(self):
        r=research("jupiter volcanoes weather satellites",DEMO)
        self.assertEqual(r["bullets"],[])
        self.assertIn("Insufficient",r["answer"])
    def test_compare(self):
        r=research("Compare methods and evaluation",DEMO,"compare")
        self.assertGreaterEqual(len({e["paper_id"] for e in r["evidence"]}),2)
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get("/").status_code,200)
        self.assertEqual(c.get("/api/health").json()["workflow"],"LangGraph")
        p=c.post("/api/upload",files={"file":("sample.txt",b"Protein folding uses structural information.","text/plain")})
        self.assertEqual(p.status_code,200)
        result=c.post("/api/research",json={"question":"What information does protein folding use?","papers":[p.json()]})
        self.assertEqual(result.status_code,200)
        self.assertTrue(result.json()["bullets"])
        self.assertEqual(c.post("/api/upload",files={"file":("blank.txt",b" ","text/plain")}).status_code,422)
        self.assertEqual(c.post("/api/research",json={"question":"x","papers":[]}).status_code,422)
if __name__=="__main__": unittest.main()
