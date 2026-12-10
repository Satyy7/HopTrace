import pytest

from app.agent.router import Shape, classify


@pytest.mark.parametrize(
    ("question", "shape"),
    [
        # Open questions, however long the lead-in: one search usually finds the entity.
        ("Which company was sued after it reported record profits?", Shape.LOOKUP),
        ("Who founded Alpha before joining Beta on October 7, 2023?", Shape.LOOKUP),
        ("Considering both reports, which city hosts the team?", Shape.LOOKUP),
        ("After the report on October 4, 2023, which player moved?", Shape.LOOKUP),
        # Yes/no questions that set claims side by side.
        ("Does the Verge article praise Alpha, while the Fortune one criticizes it?", "comparison"),
        ("Do both articles describe a change in leadership?", Shape.COMPARISON),
        ("Is the Alpha phone cheaper than the Beta phone?", Shape.COMPARISON),
        ("Does Alpha report a consistent profit compared to Beta?", Shape.COMPARISON),
        # Yes/no questions about time: a day, an order, or a change between reports.
        ("Was the lawsuit reported before the launch?", Shape.TEMPORAL),
        ("Has the coverage of Alpha changed?", Shape.TEMPORAL),
        ("Was the reporting on Alpha inconsistent?", Shape.TEMPORAL),
        ("Did both outlets cover Alpha on 2023-10-04?", Shape.TEMPORAL),
        ("After the report published on October 4, 2023, did Alpha recover?", Shape.TEMPORAL),
        ("Between the first report and the later one, was Alpha sold?", Shape.TEMPORAL),
    ],
)
def test_classify_reads_the_shape_from_the_question(question: str, shape: str) -> None:
    assert classify(question) is Shape(shape)


def test_an_unanswerable_question_gets_no_shape_of_its_own() -> None:
    # Detecting the dataset's unanswerable template would score the template, not the system.
    assert set(Shape) == {Shape.TEMPORAL, Shape.COMPARISON, Shape.LOOKUP}
