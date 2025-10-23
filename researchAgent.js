import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ToolExecutor } from "@langchain/langgraph/prebuilt";
import { StateGraph } from "@langchain/langgraph";
import { TavilySearch } from "@langchain/tavily";



const tool = new TavilySearch({
    maxResults: 5,
    name : "Tavily Search",
    description : "Useful for searching the web for recent information and news."

});



const toolList = [tool];
const toolExecutor = new ToolExecutor({ tools: toolList });



const researchState = {
  messages: {
    value: (x, y) => x.concat(y), 
    default: () => [],
  },
  
};



const llm = new ChatOpenAI({ model: "gpt-4o-mini", temperature: 0 });
const llmWithTools = llm.bind({ tools: toolList });



async function runAgent(state) {
  console.log("\n--- AGENT: THINKING & DECIDING ---");

  const result = await llmWithTools.invoke(state.messages);
  
 
  return { messages: [result] };
}


async function executeTools(state) {
  console.log("--- TOOL: EXECUTING & OBSERVING ---");
  const agentMessage = state.messages.slice(-1)[0];
  const toolCalls = agentMessage.tool_calls;

  if (!toolCalls || toolCalls.length === 0) {
    throw new Error("ExecuteTools called without tool calls.");
  }

  
  const toolMessages = await toolExecutor.batch(toolCalls);

  
  return { messages: toolMessages };
}


function routeAgent(state) {
  const lastMessage = state.messages.slice(-1)[0];
  

  if (lastMessage.tool_calls && lastMessage.tool_calls.length > 0) {
    console.log("--- ROUTER: CALLING TOOL ---");
    return "call_tool";
  } else {
  
    console.log("--- ROUTER: END RESEARCH ---");
    return "end_research";
  }
}



const workflow = new StateGraph({
    channels: researchState 
  })
  .addNode("agent", runAgent)
  .addNode("call_tool", executeTools)

  .setEntryPoint("agent")

  
  .addConditionalEdges("agent", routeAgent, {
    call_tool: "call_tool",
    end_research: StateGraph.END, 
  })


  .addEdge("call_tool", "agent");

const app = workflow.compile();




async function runResearch(query) {
  
  const initialInput = {
    messages: [new HumanMessage(query)],
  };

  const finalState = await app.invoke(initialInput);
  
 
  const finalAnswer = finalState.messages.slice(-1)[0].content;
  
  console.log("\n=================================");
  console.log("FINAL RESEARCH REPORT:");
  console.log(finalAnswer);
  console.log("=================================");
}


runResearch("What are the major challenges and recent breakthroughs in applying quantum computing to materials science?");