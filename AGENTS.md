# AGENTS.md

Detecção de fraude em cartão de crédito. O código fica em `src/fraud_detection/`; o notebook `notebooks/fraud_detection.ipynb` só chama o pacote e explica os resultados. Python 3.13.

## Comandos

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e . --group dev
ruff check .
ruff format .
jupyter nbconvert --to notebook --execute notebooks/fraud_detection.ipynb --stdout > /dev/null
```

Antes de commitar, os dois comandos do ruff precisam passar. Ao concluir uma tarefa que altera o pacote ou o notebook, o notebook precisa executar do início ao fim (último comando). O projeto não tem testes automatizados.

## Convenções

- Código em inglês; comentários, docstrings e textos em português.
- Funções no pacote, nunca no notebook.
- Gráficos usam só as cores e funções de `src/fraud_detection/viz/theme.py`.
- No notebook, todo gráfico tem um Markdown explicando como ler e o que mostra, e todo número citado no texto aparece numa saída. Nada é afirmado sem apoio no gráfico ou nos dados exibidos.
- Dependências fixadas nas versões do runtime do Colab (`pip-freeze.txt` em <https://github.com/googlecolab/backend-info>).
- Commits: Conventional Commits com descrição em português, só a linha de título. Ex.: `feat(config): adiciona constantes do projeto`.

## Limites

- Perguntar antes de fazer push, mudar dependências ou apagar arquivos.
- Nunca instalar fora do `.venv`.
- Nunca commitar o CSV da base: ela é baixada da URL em `config.DATA_URL` para `data/`, que fica fora do Git.
- Nunca usar emojis.
