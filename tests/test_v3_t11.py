"""Unit & Invariant Regression Tests for TS-CSNet V3.0 TS-T11.

Verifies:
  1. Pure-Python OLE2 legacy `.DOC` parser (`parse_legacy_doc_bytes`) recovers Chinese Q&A cleanly.
  2. Case 4 Boilerplate-Stripping Q&A Extractor (`extract_ir_qa_boilerplate_stripped`) strips corporate-history
     brochure blocks and retains late negative operational Q&A turns within the token budget!
  3. Cross-sectional orthogonal text tilt (`_cs_rank_z_orthogonal`) is strictly zero-mean, orthogonal to frozen A1,
     and strictly 0.0 neutral for uncovered stocks (preventing SZSE-vs-SSE missingness penalty).
  4. Causal PIT score tensor builder (`_build_pit_score_tensor`) strictly enforces `pub_date < signal_date`
     and is 100% invariant to appending future post-signal disclosures!
"""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts.v3_t11_04_portfolio_fusion_and_placebos import (
    _build_pit_score_tensor,
    _cs_rank_z_orthogonal,
)
from tscs_alpha.v3.text_sources import (
    extract_ir_qa_boilerplate_stripped,
    parse_legacy_doc_bytes,
)


class TestV3T11FullDevPipeline(unittest.TestCase):
    def test_legacy_doc_utf16le_parser(self) -> None:
        """Pure-Python OLE2 .DOC parser extracts UTF-16LE Chinese Q&A cleanly without LibreOffice."""
        body = (
            "四川某上市公司投资者关系活动记录表\r\n"
            "问1：请问公司目前下游订单和产能利用率情况如何？\r\n"
            "答1：目前下游订单明显回暖，产线维持高负荷运转，预计明年新产品进入批量交付阶段。"
        )
        fake_ole = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32 + body.encode("utf-16-le") + b"\x00" * 16
        txt, st = parse_legacy_doc_bytes(fake_ole)
        self.assertEqual(st, "PARSE_OK")
        self.assertIn("下游订单明显回暖", txt)
        self.assertIn("批量交付阶段", txt)

    def test_case4_boilerplate_stripper_preserves_late_negative_qa(self) -> None:
        """Front-loaded corporate-brochure history must NOT push late negative operational Q&A out of window."""
        brochure = (
            "1、介绍公司基本情况。\n"
            "本公司成立于2000年，是国家级重点高新技术企业，连续三年蝉联行业世界第一位，承建国家工程研究中心，搭建全球研发体系。"
            + "公司始终秉承创新精神，荣获多项国家级荣誉，打造世界一流制造平台。" * 35
            + "\n2、公司的核心竞争力与荣誉。\n"
            + "公司搭建全球服务网络，蝉联多项世界第一，连续多年获得行业领军企业称号。" * 25
        )
        late_qa = (
            "\n3、请问目前公司订单、毛利率和交付情况如何？\n"
            "答：由于搬迁影响交付，今年整体订单及收入有所下滑，下游需求疲软且原材料涨价导致毛利率承压，部分扩产项目推迟。"
        )
        full_doc = brochure + late_qa
        self.assertGreater(len(full_doc), 1500)
        ex = extract_ir_qa_boilerplate_stripped(full_doc, max_chars=900)
        self.assertIn("订单及收入有所下滑", ex)
        self.assertIn("毛利率承压", ex)

    def test_orthogonal_tilt_zero_for_uncovered_and_orthogonal_to_a1(self) -> None:
        """Text tilt must be strictly 0.0 for uncovered stocks and orthogonal to frozen A1 on covered stocks."""
        rng = np.random.default_rng(11)
        n = 60
        valid = np.ones(n, dtype=bool)
        a1 = rng.normal(size=n)
        raw_text = np.full(n, np.nan)
        # Cover half the stocks (e.g. SZSE only) with signal correlated with A1
        raw_text[:30] = 0.8 * a1[:30] + rng.normal(scale=0.5, size=30)
        z_orth = _cs_rank_z_orthogonal(raw_text, a1, valid)
        # Uncovered stocks MUST be exact 0.0 neutral
        self.assertTrue(np.all(z_orth[30:] == 0.0))
        # Covered stocks MUST be orthogonal to A1
        corr = float(np.corrcoef(z_orth[:30], a1[:30])[0, 1])
        self.assertAlmostEqual(corr, 0.0, places=5)

    def test_pit_score_tensor_strict_causal_and_future_append_invariant(self) -> None:
        """Appending future announcements or same-day announcements must NOT alter signal_date scores."""
        panel = SimpleNamespace(
            stock_codes=np.array([f"sz.0000{i:02d}" for i in range(25)]),
            signal_dates=np.array(["2018-05-02", "2018-06-01"]),
            valid_mask=np.ones((2, 25), dtype=bool),
            member_idx=np.vstack([np.arange(25), np.arange(25)]),
        )
        scores_a1 = np.random.default_rng(42).normal(size=(2, 25))
        rows = [{"security_id": f"sz.0000{i:02d}", "pub_date": "2018-04-25", "sig": float(i - 12)} for i in range(25)]
        df_base = pd.DataFrame(rows)
        # Add same-day (2018-05-02 -> NOT < signal_date!) and future (2018-05-20) events!
        df_fut = pd.concat([
            df_base,
            pd.DataFrame([
                {"security_id": "sz.000000", "pub_date": "2018-05-02", "sig": 999.0},
                {"security_id": "sz.000001", "pub_date": "2018-05-20", "sig": -999.0},
            ]),
        ], ignore_index=True)

        z1, c1 = _build_pit_score_tensor(panel, scores_a1, df_base, "sig", max_age_days=60)
        z2, c2 = _build_pit_score_tensor(panel, scores_a1, df_fut, "sig", max_age_days=60)
        # On 2018-05-02 (k=0), neither same-day nor future event may change z!
        np.testing.assert_allclose(z1[0], z2[0], atol=1e-12)
        self.assertTrue(np.array_equal(c1[0], c2[0]))


if __name__ == "__main__":
    unittest.main()
