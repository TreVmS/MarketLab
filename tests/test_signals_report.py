from html.parser import HTMLParser
from marketlab.signals.report import build_html
class ReportReader(HTMLParser):
    def __init__(self):super().__init__();self.tags=[];self.words=[]
    def handle_starttag(self,tag,attrs):
        self.tags.append(tag)
        assert not any(key in ('src','href','action','onload','onclick') for key,value in attrs)
    def handle_data(self,data):self.words.append(data)
def test_portfolio_report_is_readable_without_remote_assets_or_javascript():
    p=ReportReader();p.feed(build_html());p.close()
    assert p.tags.count('table')==2 and p.tags.count('caption')==2
    assert not {'script','iframe','form','img','object'} & set(p.tags)
    words=' '.join(p.words);assert '24 completed hourly intervals' in words and '15.00' in words
    assert 'generated in memory' in words and 'not a quotation' in words
