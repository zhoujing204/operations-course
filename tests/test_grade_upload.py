from unittest.mock import Mock
import json

import pytest
from util import report_submission


def setup(tmp_path,supported=True):
    path=tmp_path/'report.pdf';path.write_bytes(b'%PDF-1.4\nsynthetic\n%%EOF')
    config=tmp_path/'config.json';config.write_text(json.dumps({'server_url':'http://127.0.0.1:8000'}))
    http=Mock();http.get.return_value.status_code=200
    http.get.return_value.json.return_value={'active_course_run_id':'2027-spring','submission_email_supported':True,'code_test_score_supported':supported}
    http.post.return_value.status_code=201
    http.post.return_value.json.return_value={'submission_id':'synthetic','student_email':'s@example.com'}
    return path,config,http


@pytest.mark.parametrize('score,maximum',[(0,100),(200,200),(117,117)])
def test_raw_code_grade_and_maximum_are_in_upload_and_request_identity(tmp_path,monkeypatch,score,maximum):
    path,config,http=setup(tmp_path)
    monkeypatch.setattr(report_submission,'open_assessment_after_upload',Mock(return_value={}))
    student={'class_id':'class1','student_id':'s1','name':'Student','email':'s@example.com'}
    report_submission.submit_pdf_report(path,student,4,code_test_score=score,code_test_max_score=maximum,config_path=config,session=http)
    options=http.post.call_args.kwargs
    assert options['data']['code_test_score']==score
    assert options['data']['code_test_max_score']==maximum
    first=options['headers']['Idempotency-Key']
    report_submission.submit_pdf_report(path,student,4,code_test_score=score,code_test_max_score=maximum,config_path=config,session=http)
    assert http.post.call_args.kwargs['headers']['Idempotency-Key']==first
    changed=1 if score==0 else 0
    report_submission.submit_pdf_report(path,student,4,code_test_score=changed,code_test_max_score=maximum,config_path=config,session=http)
    assert http.post.call_args.kwargs['headers']['Idempotency-Key']!=first


def test_old_server_cannot_silently_discard_code_grade(tmp_path):
    path,config,http=setup(tmp_path,supported=False)
    with pytest.raises(report_submission.ReportSubmissionError,match='升级并重启'):
        report_submission.submit_pdf_report(path,{'class_id':'c','student_id':'s','name':'Student','email':'s@example.com'},1,code_test_score=90,config_path=config,session=http)
    http.post.assert_not_called()
