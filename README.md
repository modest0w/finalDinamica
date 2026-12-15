## ENTREGAS PARCIAIS

As entregas parciais correspondem às etapas de modelagem matemática do manipulador robótico ORCA, de configuração RRPR (Rotacional–Rotacional–Prismática–Rotacional). Os códigos foram desenvolvidos em Python, utilizando principalmente a biblioteca SymPy para a realização dos cálculos simbólicos.

Os arquivos referentes a essas entregas estão disponibilizados no formato Jupyter Notebook (`.ipynb`), conforme descrito a seguir:

### `forward_kinematics.ipynb` — Cinemática direta

Contém a modelagem da cinemática direta do manipulador utilizando a convenção de Denavit-Hartenberg (DH). Nesse arquivo, são desenvolvidas as matrizes de transformação homogênea individuais e a matriz de transformação resultante, permitindo determinar simbolicamente a posição e a orientação do efetuador em função das variáveis articulares.

### `inverse_kinematics.ipynb` — Cinemática inversa

Contém o desenvolvimento preliminar da cinemática inversa do manipulador, utilizando operações algébricas com matrizes de transformação homogênea e suas respectivas inversas.

O objetivo dessa etapa é estabelecer as relações matemáticas necessárias para determinar as variáveis articulares a partir da posição e da orientação desejadas do efetuador. A solução analítica correspondente à configuração RRPR final encontra-se implementada no programa principal.

### `jacobian.ipynb` — Matriz Jacobiana

Contém o desenvolvimento simbólico dos Jacobianos geométrico e analítico do manipulador, considerando as contribuições das articulações rotacionais e prismática para as velocidades linear e angular do efetuador.

Essa etapa estabelece a relação entre as velocidades articulares e as velocidades do efetuador no espaço cartesiano.

### `dynamic_modeling.ipynb` — Modelagem dinâmica

Contém a modelagem dinâmica simbólica do manipulador por meio do método de Kane. São desenvolvidas as equações de movimento das quatro articulações, considerando as massas, os centros de massa, os tensores de inércia, os efeitos gravitacionais, centrífugos e de Coriolis.

A modelagem também contempla simbolicamente os efeitos de atrito, empuxo, perturbações e cargas externas aplicadas aos elos e ao efetuador.

## Entrega final — `kinematics_ORCA.py`

O arquivo `kinematics_ORCA (2).py` corresponde ao programa principal do projeto, reunindo a implementação numérica das principais etapas de modelagem do manipulador ORCA em um único código Python.

O programa apresenta uma interface interativa por meio do terminal, permitindo que o usuário forneça as variáveis articulares ou as coordenadas cartesianas desejadas e obtenha os respectivos resultados.

As principais funcionalidades implementadas são:

- **Cinemática direta:** determinação da posição e da inclinação do efetuador a partir das variáveis articulares fornecidas pelo usuário.
- **Cinemática inversa:** determinação das variáveis articulares a partir das coordenadas cartesianas e da inclinação desejada da ferramenta.
- **Trajetória cartesiana:** geração de uma trajetória retilínea entre dois pontos definidos pelo usuário, utilizando interpolação cartesiana e cinemática inversa para determinar as configurações articulares ao longo do percurso.
- **Verificação dos limites articulares:** análise das restrições de posição e velocidade de cada articulação, identificando configurações e trajetórias que ultrapassam os limites estabelecidos.
- **Representação do manipulador:** construção do modelo DH na Robotics Toolbox, incorporando as massas, os centros de massa e os tensores de inércia dos componentes, sem a necessidade de importar arquivos URDF ou meshes.
- **Análise dinâmica:** cálculo numérico das posições, velocidades, acelerações, torques e força articular ao longo da trajetória, utilizando a formulação de Euler-Lagrange.
- **Geração de gráficos:** apresentação de 16 gráficos, correspondentes à posição, velocidade, aceleração e esforço de cada uma das quatro articulações.
- **Exportação dos resultados:** armazenamento automático dos gráficos no formato PNG e dos resultados numéricos no formato CSV, no diretório `resultados_ORCA`.

As equações de cinemática direta, cinemática inversa e dinâmica inversa são implementadas no próprio código, sem utilizar funções prontas da Robotics Toolbox para a resolução desses cálculos. A biblioteca é utilizada para a construção e visualização do modelo do manipulador.

A análise dinâmica numérica considera um modelo aproximado de corpos rígidos, com propriedades inerciais adaptadas ao manipulador RRPR, desconsiderando atritos, cargas externas, empuxo e inércias dos atuadores.
