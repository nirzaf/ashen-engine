"""A list of work that is ended again leaves the crew to whoever has it by then."""
import unittest
from unittest import mock

from studio import crew


class EndedAgain(unittest.TestCase):
    def began(self):
        """A list that has the crew. Its foreman hires nobody here."""
        job = crew.Job(abs, [1, 2, 3])
        job.asked = False                                        # also where there is one core only
        with mock.patch.object(job, "wants_help", lambda *_: True), mock.patch.object(crew.Foreman, "run", lambda _: None):
            job.call()
        self.assertIsNotNone(job.foreman)
        return job

    def tearDown(self):
        if crew.parting: crew.parting.cancel()

    def test_a_second_close_does_nothing(self):
        job = self.began()
        job.close()
        job.close()
        self.assertFalse(crew.busy.locked())

    def test_a_second_close_leaves_the_crew_to_who_has_it_now(self):
        first = self.began()
        first.close()
        second = self.began()
        first.close()
        self.assertTrue(crew.busy.locked())
        second.close()
        self.assertFalse(crew.busy.locked())


if __name__ == "__main__":
    unittest.main()
