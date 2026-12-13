"""Concordancia sistema vs. jueces (métricas del protocolo) y rutas de valoración."""

from contextlib import closing
import sqlite3
import unittest

import agreement
import main
import test_recording_routes as fixtures


class MetricsTests(unittest.TestCase):
    def test_majority_reference_needs_three_judges_and_no_tie(self):
        self.assertEqual(agreement.reference_decision(["Bueno", "Bueno", "Nulo"]), "Bueno")
        self.assertEqual(agreement.reference_decision(["Nulo", "Nulo", "Bueno"]), "Nulo")
        self.assertIsNone(agreement.reference_decision(["Bueno", "Nulo"]))
        self.assertIsNone(agreement.reference_decision(["Bueno", "Bueno", "Nulo", "Nulo"]))

    def test_metrics_match_hand_computed_values(self):
        # VP=6, FP=1, FN=2, VN=11 (20 intentos).
        pairs = ([("Bueno", "Bueno")] * 6 + [("Bueno", "Nulo")] + [("Nulo", "Bueno")] * 2
                 + [("Nulo", "Nulo")] * 11)
        m = agreement.agreement_metrics(pairs)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"], m["n"]), (6, 1, 2, 11, 20))
        self.assertAlmostEqual(m["accuracy"], 17 / 20)
        self.assertAlmostEqual(m["precision"], 6 / 7)
        self.assertAlmostEqual(m["sensitivity"], 6 / 8)
        self.assertAlmostEqual(m["f1"], 2 * (6 / 7) * (6 / 8) / ((6 / 7) + (6 / 8)))
        # po = 0.85; pe = 0.35*0.40 + 0.65*0.60 = 0.53; kappa = 0.32/0.47
        self.assertAlmostEqual(m["kappa"], 0.32 / 0.47)

    def test_acceptance_requires_all_three_criteria(self):
        perfect = [("Bueno", "Bueno")] * 5 + [("Nulo", "Nulo")] * 5
        self.assertTrue(agreement.agreement_metrics(perfect)["accepted"])
        self.assertAlmostEqual(agreement.agreement_metrics(perfect)["kappa"], 1.0)
        chance = [("Bueno", "Bueno"), ("Bueno", "Nulo"), ("Nulo", "Bueno"), ("Nulo", "Nulo")]
        self.assertAlmostEqual(agreement.agreement_metrics(chance)["kappa"], 0.0)
        self.assertFalse(agreement.agreement_metrics(chance)["accepted"])

    def test_fleiss_kappa_known_values(self):
        self.assertAlmostEqual(agreement.fleiss_kappa([["Bueno"] * 3, ["Nulo"] * 3]), 1.0)
        # Dos videos con 2-1: P_i = 1/3 cada uno; p_bueno = p_nulo = 0.5 -> (1/3-0.5)/0.5
        value = agreement.fleiss_kappa([["Bueno", "Bueno", "Nulo"], ["Nulo", "Nulo", "Bueno"]])
        self.assertAlmostEqual(value, -1 / 3)

    def test_kappa_levels_follow_landis_and_koch(self):
        self.assertEqual(agreement.kappa_level(0.61), "Sustancial")
        self.assertEqual(agreement.kappa_level(0.60), "Moderada")
        self.assertEqual(agreement.kappa_level(0.9), "Casi perfecta")
        self.assertEqual(agreement.kappa_level(None), "Sin datos")

    def test_report_groups_by_lift_and_counts_pending(self):
        attempts = [
            {"lift_type": "Squat", "ai_result": "Bueno", "votes": ["Bueno", "Bueno", "Nulo"]},
            {"lift_type": "Squat", "ai_result": "Nulo", "votes": ["Nulo", "Nulo", "Nulo"]},
            {"lift_type": "Deadlift", "ai_result": "Bueno", "votes": ["Nulo", "Nulo", "Bueno"]},
            {"lift_type": "Deadlift", "ai_result": "Bueno", "votes": ["Bueno"]},
            {"lift_type": "Bench", "ai_result": "Sin evaluar", "votes": ["Bueno"] * 3},
        ]
        report = agreement.build_report(attempts)
        self.assertEqual(report["pending"], 1)
        self.assertEqual(report["without_ai"], 1)
        self.assertEqual(report["by_lift"]["Squat"]["accuracy"], 1.0)
        self.assertEqual(report["by_lift"]["Deadlift"]["fp"], 1)
        self.assertEqual(report["overall"]["n"], 3)


class EvaluationRouteTests(unittest.TestCase):
    def setUp(self):
        fixtures.RecordingRouteTests.setUp(self)
        with self.db_factory() as db:
            for lift, result in [("Squat", "Bueno"), ("Deadlift", "Nulo")]:
                db.add(main.Attempt(athlete_id=1, lift_type=lift, ai_result=result, image_path="",
                                    video_path="/uploads/attempts/videos/test.webm"))
            db.commit()
        with closing(sqlite3.connect(main.DB_PATH)) as conn, conn:
            conn.execute("INSERT INTO users (username, password_hash) VALUES ('juez2', 'x'), ('juez3', 'x')")

    def judge(self, username, attempt_id, decision):
        with self.client.session_transaction() as session:
            session["user"] = username
        return self.client.post("/evaluation", data={"attempt_id": attempt_id, "decision": decision})

    def test_judging_page_hides_the_system_result(self):
        page = self.client.get("/evaluation").get_data(as_text=True)
        self.assertIn("Intento #1", page)
        self.assertIn("Sentadilla", page)
        self.assertNotIn("Resultado del sistema", page)
        self.assertNotIn(">Bueno<", page)

    def test_each_judge_votes_once_and_can_change_the_vote(self):
        self.assertEqual(self.judge("admin", 1, "Nulo").status_code, 302)
        self.judge("admin", 1, "Bueno")
        with self.db_factory() as db:
            rows = db.query(main.JudgeEvaluation).all()
            self.assertEqual([(r.attempt_id, r.decision) for r in rows], [(1, "Bueno")])
        # El siguiente intento pendiente para este juez es el #2.
        self.assertIn("Intento #2", self.client.get("/evaluation").get_data(as_text=True))

    def test_invalid_votes_are_rejected(self):
        self.assertEqual(self.judge("admin", 1, "Tal vez").status_code, 400)
        self.assertEqual(self.judge("admin", 99, "Bueno").status_code, 404)

    def test_agreement_report_uses_the_majority_of_three_judges(self):
        for user in ("admin", "juez2", "juez3"):
            self.judge(user, 1, "Bueno")
        self.judge("admin", 2, "Bueno")
        self.judge("juez2", 2, "Nulo")
        self.judge("juez3", 2, "Nulo")
        response = self.client.get("/agreement")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("Kappa de Cohen", page)
        csv_text = self.client.get("/agreement.csv").get_data(as_text=True)
        self.assertIn("1,Sentadilla", csv_text)
        self.assertIn(",Bueno,3,0,Bueno,si,no", csv_text)
        self.assertIn(",Nulo,1,2,Nulo,si", csv_text)

    def test_judges_see_the_clean_video_when_there_is_one(self):
        with self.db_factory() as db:
            attempt = db.get(main.Attempt, 1)
            attempt.clean_video_path = "/uploads/attempts/videos/test_limpio.webm"
            db.commit()
        page = self.client.get("/evaluation?attempt_id=1").get_data(as_text=True)
        self.assertIn("test_limpio.webm", page)
        self.assertNotIn("no es completamente a ciegas", page)
        page = self.client.get("/evaluation?attempt_id=2").get_data(as_text=True)
        self.assertIn("no es completamente a ciegas", page)

    def test_pages_require_login(self):
        client = main.app.test_client()
        self.assertEqual(client.get("/evaluation").status_code, 302)
        self.assertEqual(client.get("/agreement").status_code, 302)
        self.assertEqual(client.get("/agreement.csv").status_code, 302)


if __name__ == "__main__":
    unittest.main()
