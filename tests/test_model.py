"""Fast end-to-end training smoke test: the model must beat the baseline."""
from src.data import load_customers, split_X_y
from src.evaluate import evaluate
from src.model import build_baseline, make_split, train


def test_model_beats_baseline_on_holdout():
    X, y = split_X_y(load_customers())
    model, baseline, data = train(X, y)

    model_metrics = evaluate(model, data.X_test, data.y_test)
    baseline_metrics = evaluate(baseline, data.X_test, data.y_test)

    # Holdout ROC AUC comfortably beats the majority-class baseline (~0.5).
    assert model_metrics.roc_auc > 0.7
    assert model_metrics.roc_auc > baseline_metrics.roc_auc + 0.1
    # PR AUC should also beat the positive-class prevalence baseline.
    assert model_metrics.pr_auc > baseline_metrics.pr_auc


def test_split_is_deterministic():
    X, y = split_X_y(load_customers())
    a = make_split(X, y)
    b = make_split(X, y)
    assert list(a.X_test.index) == list(b.X_test.index)


def test_confusion_matrix_shape():
    X, y = split_X_y(load_customers())
    model, _, data = train(X, y)
    metrics = evaluate(model, data.X_test, data.y_test)
    assert metrics.confusion.shape == (2, 2)
    assert isinstance(metrics.report, str) and "precision" in metrics.report


def test_baseline_predicts_single_class():
    X, y = split_X_y(load_customers())
    data = make_split(X, y)
    baseline = build_baseline().fit(data.X_train, data.y_train)
    preds = baseline.predict(data.X_test)
    assert len(set(preds)) == 1
