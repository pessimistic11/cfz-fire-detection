from scripts.local_fire_patch_r1_20261001.acceptance import metrics
from scripts.image_classifier_20261001.metrics import summarize


def test_independent_count_metrics_match_scoring_reference():
    labels=[1,1,0,0];scores=[.9,.2,.8,.1];predictions=[1,0,1,0]
    part=[{'true_label':y,'score':s,'pred':p} for y,s,p in zip(labels,scores,predictions)]
    actual=metrics(part)
    assert actual==summarize(labels,scores,predictions=predictions)
    assert actual['tp']==actual['fp']==actual['fn']==actual['tn']==1
    assert actual['roc_auc']==.75 and actual['f1']==.5


def test_all_negative_source_remains_inapplicable_for_f1_and_auc():
    part=[{'true_label':0,'score':.7,'pred':1},{'true_label':0,'score':.1,'pred':0}]
    actual=metrics(part)
    assert actual['f1'] is None and actual['recall'] is None
    assert actual['roc_auc'] is None and actual['pr_auc'] is None
    assert actual['fp']==actual['tn']==1 and actual['specificity']==.5
