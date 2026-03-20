install uv ¿que es?

init_chat_model como forma general de inicializar modelos, alguna otra forma wold be convinient specially for new models. Preferentemente cargar modelos usando init_chat_model

.stream() reduce la latencia y nos da el efecto de irse generando
_Investigar cómo manejar stream desde lo que sería el "Frontend"_

when calling a tool we get an empty ai message cuz en otros parametros manda a llamar la tool, se obtiene el toolMessage and then we get the response

![[Pasted image 20260318033026.png]]

Checar documentacion del mutlimodal

command langgraph y luego checar como "desplegar" en langsmith. Hay que importar el agente, so hay que checar cómo se hace cuando haya multiples ficheros

Manage state is more about defining tools for updating specific facts for the convesation, esto es para que no nos jodamos el contexto ToolRuntime es la clave

A la hora de crear subagentes, definimos las tools para cada uno y los unimos por un coordinator, that cordinator will just give us information como si fueran tools cada agente

playwright

Usar middleware como mediador de formas de manejar el contexto, o de acciones durante la conversacion

checar el human-in-the-loop part of the notebook

MATRIZ PARA DIFERENCIAR MIDDLEWARE

![[Pasted image 20260318045114.png]]
