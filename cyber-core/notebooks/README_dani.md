Resumen de lo que he hecho hoy

Despues de hacer tonterias con el dataset de mierda ese, he cambiado al otro
Lo he descargado y me he puesto a investigar, no es un csv como tal, es un parquetfile

Este parquetfile sirve para dividir una cantidad masiva de datos en diferentes grupos, ironicamente este solo tiene un grupo xd

Me he pasado TODA la tarde intentando manipular el dataset entero. Pero siempre me petaba, era totalmente ineficiente.

Evidentemente intentaba convertir el parquet file a Pandas pillando solo algunos datos(read_group_rows(0).slice(0,100000).topandas()), pero no servia porq el dataset ya esta bastante limpio y los 100k primeros solo cogia cosas benignas, si cogia otro trozo, solo cogia benignas y ddos, otro trozo: benignas y bruteforce... Ya ves el problema

Entonces, he tenido una idea para coger un sub dataset de 100k rows solo pero que preserve la proporcion de 78% benigno 22%maligno (son numeros que he sacado haciendo los experimentos q veras en el notebook pero con el dataset entero):

creo un Parquet file con

`table = pq.ParquetFile("test/cic-collection.parquet")`

Creo un generador de numeros aleatorios con la misma semilla (esto era la parte mas fumada he tenido q preguntarle al chat como generar cosas randoms con numpy)

`rng = np.random.default_rng(50)`

Creo una lista `selected = []`

A partir de alli, itero sobre todo el dataset de batch en batch copn tamaño 100k
`for batch in table.iter_batches(batch_size=100_000):`

Para cada batch lo convierto en un dataframe de pandas

`df = batch.to_pandas()`

Y aqui viene la linea mas jodida de interpretar pero la genialidad

Como quiero aprox 100k filas y que sean randoms, creo una lista de valores randoms del 0 al 1 con `rng.random(len(df))`. Esto puede dar por ejemplo si len(df) es 5 pues [0.24, 0.112, 0.24, 0.754, 0.001].

Vale, teniendo esta lista, la comparamos con un numero concreto, exactamente la probabilidad de escoger una fila para el dataset limpio, que es 100.000 partido por el numero total de filas del dataset bruto, aqui se entiende no? Simplemente si quiero elegir 100k pal dataset limpio, la probabilidad de mirar uan fila en concreto del dataset sucio y que haya sido seleccionada pues es 100k/num total de filas brutas. facil

Pues entonces para cada valor de la lista esta de rng.random lo comparamos a ver si es mas pequeño que el valor ese concreto. `rng.random(len(df)) < (100_000 / table.metadata.num_rows)`

Al final mask sera una lista final de [True, False, False, False, False, True, False]...

Pues entonces, para este batch, imagina que hemos seleccionado unas 900 filas solo. 
Añadimos a la lista selected el Dataframe del batch pero filtrado solo segun la lista [True, False...]. Esto lo he mirado y se hace con `df.loc[mask]`

Al acabar el bucle, juntamos todos los dataframes que tenemos en selected con 
`dataset = pd.concat(selected, ignore_index=True)`

Y ale! Ya tenemos el dataset con 100k filas solo que no nos peta el puto ordenador.

Si te fijas en todos los experimentos que he hecho, mantiene la proporcion de ataques/malignos del 78% 22%

Lo ultimo que he hecho ha sido 

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_dataset,
    Y_dataset,
    test_size=0.2,
    stratify=Y_dataset,
    random_state=42
)```

Y está todo correcto.A continuacion hare el primer modelo con Regresion Logistica, no se si me dara tiempo a pusheartelo
