"""
Cópia de produção do que a tela precisa do laboratório (`src/robusta_ml/`).

Por que existe: `src/distribuicao/` tem de rodar sozinha — copiada para outra máquina, ou executada
pelo GitHub Actions, sem o pacote de laboratório no caminho de importação. Duplicar é deliberado:
o laboratório continua livre para mudar sem quebrar a publicação diária.

O preço da duplicação é a deriva silenciosa, e o antídoto é
`tests/test_distribuicao_sincronizada.py`: ele compara estes arquivos com os originais e falha se
alguém editar de um lado só. **Nenhum arquivo aqui deve ser editado à mão** — mude no laboratório
e recopie.
"""
