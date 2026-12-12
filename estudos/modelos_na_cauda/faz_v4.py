import pathlib
A=pathlib.Path(__file__).parent
t=(A/"grade_tpl.html").read_text(encoding="utf-8")
R=[("<title>Grade do KNN, uma média por vez</title>","<title>KNN no decil 0 da v4</title>"),
("<h1>Grade do KNN, uma média por vez</h1>","<h1>KNN no decil 0 da v4</h1>"),
("O dia entra quando o afastamento de uma só média está abaixo do corte do treino do papel. A v3 diz \"sobe\" em todos esses dias.","Estudo com os 18 bancos e elétricas da v4, horizonte de 45 pregões. O dia entra quando o afastamento de uma só média está no decil 0 do treino do papel (abaixo do corte de 10%). A v4 avisa \"não cai\" em todos esses dias. Os 18 papéis foram escolhidos em 04/11/2026 olhando o período máximo, por isso a v4 aqui já parte inflada."),
("e diz \"sobe\" quando mais da metade deles subiu.","e avisa \"não cai\" quando mais da metade deles não caiu."),
("1. O ranking das 630 combinações","1. O ranking das 63 combinações"),("Em todas as 630 o KNN","Em todas as 63 o KNN"),
("HS=[10,15,20,30,45],QS=[.025,.05]","HS=[45],QS=[.1]"),("630 combinações; 500 séries","63 combinações; 500 séries"),
("(11, 25, 45 e 67 por divisão)","(4, 8, 13 e 16 por divisão)"),("Sementes 33000 a 33499","Sementes 34000 a 34499"),
("seção \"PRÉ-REGISTRO — a grade do KNN, uma média por vez, quase 100 papéis (01/12/2026)\"","<code>planning/DIARIO_MODELOS_NA_CAUDA.md</code>, seção \"Estudo à parte: o KNN no decil 0 da v4\""),
("<code>planning/PLAN.md</code>, <code>planning/DIARIO","<code>planning/DIARIO"),
("2. Mapa de janela e horizonte","2. Mapa das médias"),
("<span class=\"lado\">disse sobe</span>","<span class=\"lado\">avisou</span>"),("<span class=\"lado\">não disse</span>","<span class=\"lado\">calado</span>"),
("<span class=\"cab\">subiu</span><span class=\"cab\">não subiu</span>","<span class=\"cab\">não caiu</span><span class=\"cab\">caiu</span>"),
("<option value=\"1\">KNN disse sobe</option><option value=\"0\">KNN não disse</option>","<option value=\"1\">KNN avisou</option><option value=\"0\">KNN calado</option>"),
("<option value=\"\">subiu ou não</option><option value=\"1\">subiu</option><option value=\"0\">não subiu</option>","<option value=\"\">caiu ou não</option><option value=\"1\">não caiu</option><option value=\"0\">caiu</option>"),
("'votos de alta','KNN','retorno','subiu'","'votos de não cair','KNN','retorno','não caiu'"),("cor('k','sobe')","cor('k','avisa')"),
("'alta na cauda de treino','alta em todos os dias de teste'","'não caiu, cauda de treino','não caiu, todos os dias de teste'"),
("A v3 disse \"sobe\" em todos estes dias.","A v4 avisou em todos estes dias."),
("<dd>1 se o retorno no horizonte é maior que zero.</dd>","<dd>1 (\"não caiu\") se o retorno em 45 pregões é maior que zero; 0 (\"caiu\") se é zero ou negativo.</dd>"),
("Precisão</dt><dd>Verdadeiros positivos ÷ dias em que a regra disse \"sobe\".","Precisão</dt><dd>Verdadeiros positivos ÷ dias em que a regra avisou."),
("Na v3, é a fração de altas da cauda.","Na v4, é a fração da cauda que não caiu."),
("A v3 ordena pelo percentil","A v4 ordena pelo percentil")]
for a,b in R:
    assert a in t,a; t=t.replace(a,b)
import re
t=re.sub(r"\bv3\b","v4",t)
t=t.replace("<i style=\"background:var(--v4)\"","<i style=\"background:var(--v3)\"").replace("var(--v4)","var(--v3)")
(A/"v4_tpl.html").write_text(t,encoding="utf-8")
m=(A/"monta_grade.py").read_text(encoding="utf-8")
for a,b in [('"grade_out.pkl"','"v4_out.pkl"'),('"grade_tpl.html"','"v4_tpl.html"'),('planning/html/knn_grade_uma_media.html','planning/html/knn_decil0_v4.html'),('"varre.html"','"varre_v4.html"'),
            ("C.index((45, .025, w, 5))","C.index((45, .1, w, 5))")]:
    assert a in m,a; m=m.replace(a,b)
m=m.replace("for w in (5, 10, 20, 30, 45, 60, 90, 130, 200):\n    a = T","for w in ():\n    a = T")
(A/"monta_v4.py").write_text(m,encoding="utf-8")
