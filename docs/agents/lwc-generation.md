# LWC Generation Pipeline

## Overview

The Lightning Web Component (LWC) Generation Pipeline is a sophisticated multi-stage agent system designed to create complete Salesforce Lightning Web Components through an orchestrated workflow. Unlike single-step code generation, this pipeline follows the natural development flow of LWC components by generating HTML templates, JavaScript controllers, and Apex backend services in distinct, sequential stages.

## Pipeline Architecture

### Sequential Generation Stages

The LWC Generation Pipeline consists of four core stages, each handled by specialized agents:

1. **HTML Template Generation** (`generate_lwc_html`)
2. **JavaScript Controller Generation** (`generate_lwc_js`)
3. **Apex Controller Generation** (`generate_lwc_apex`)
4. **Component Finalization** (`generate_lwc_code`)

### Stage Coordination

Each stage uses LangGraph's `Command` pattern to:

- Pass generated content to the next stage
- Maintain implementation consistency across layers
- Enable conditional logic (e.g., skipping Apex generation when not needed)
- Preserve conversational context throughout the process

## Stage 1: HTML Template Generation

### Agent: `generate_lwc_html`

**Location**: `src/agents/generator_agents.py:354`

### Purpose

Generates production-ready HTML templates following Carbon Design System patterns and Salesforce Lightning Design System (SLDS) conventions.

### Key Features

#### Context Analysis

- **Carbon Patterns**: Analyzes retrieved Carbon Design System components and patterns
- **HTML Patterns**: Leverages existing LWC HTML structures from the codebase
- **Implementation Guide**: Uses comprehensive prompts for architectural guidance

#### Code Generation Strategy

```python
# Context building from multiple sources
html_context = []

# Carbon Design System patterns
if chunks.get("carbon_patterns"):
    carbon_patterns = []
    for chunk in chunks["carbon_patterns"]:
        carbon_patterns.append(chunk.page_content)
    html_context.append("Carbon Design Patterns:\n" + "\n\n".join(carbon_patterns))

# HTML implementation patterns
if chunks.get("primary_chunks", {}).get("html"):
    patterns = []
    for chunk in chunks["primary_chunks"]["html"]:
        patterns.append(chunk.page_content)
    html_context.append("HTML Implementation Patterns:\n" + "\n\n".join(patterns))
```

#### Prompt Engineering

- **Conversational Style**: "Let's build this component. I'll start with the HTML template..."
- **Pattern Adherence**: Strict Carbon Design System compliance
- **Field Validation**: Only uses object/field API names from context
- **Progressive Disclosure**: Sets up for JavaScript controller implementation

### Output Format

```html
<template>
  <!-- Carbon Design System compliant structure -->
  <div class="slds-card">
    <div class="slds-card__header">
      <!-- Component header with Carbon patterns -->
    </div>
    <div class="slds-card__body">
      <!-- Main component functionality -->
    </div>
  </div>
</template>
```

### Stage Transition

```python
return Command(
    update={
        "generated_html": response.content,
        "implementation_guide": implementation_guide,
    },
    goto="lwc_js_generator",
)
```

## Stage 2: JavaScript Controller Generation

### Agent: `generate_lwc_js`

**Location**: `src/agents/generator_agents.py:468`

### Purpose

Creates JavaScript controllers that perfectly complement the generated HTML template, implementing proper event handling, data binding, and Lightning Platform integration.

### Key Features

#### HTML-Aware Generation

- **Template Analysis**: References the generated HTML template from Stage 1
- **Element Mapping**: Ensures JavaScript properties and methods align with HTML structure
- **Event Coordination**: Implements handlers for HTML elements and user interactions

#### Context Integration

````python
js_context = []

# Add generated HTML for reference
if generated_html:
    js_context.append(
        f"Generated HTML Template:\n```html\n{generated_html}\n```\n"
    )

# Add JS patterns from codebase
if chunks.get("primary_chunks", {}).get("js"):
    patterns = []
    for chunk in chunks["primary_chunks"]["js"]:
        patterns.append(chunk.page_content)
    js_context.append("JavaScript Implementation Patterns:\n" + "\n\n".join(patterns))
````

#### Lightning Platform Integration

- **@wire Adapters**: Only uses wire adapters found in context
- **Lightning Data Service**: Implements proper LDS patterns
- **Event Handling**: follows Lightning event patterns
- **Lifecycle Management**: Proper connectedCallback, disconnectedCallback usage

### Code Generation Patterns

#### Property Definitions

```javascript
import { LightningElement, track, wire } from "lwc";

export default class ComponentName extends LightningElement {
  @track data = [];
  @track isLoading = false;
  @track error;

  // Properties matching HTML template elements
}
```

#### Event Handling

```javascript
handleButtonClick(event) {
    // Event handling that maps to HTML template buttons
    const buttonName = event.target.name;
    // Implementation based on HTML structure
}
```

### Stage Transition

```python
return Command(
    update={"generated_js": response.content},
    goto="lwc_apex_generator"
)
```

## Stage 3: Apex Controller Generation

### Agent: `generate_lwc_apex`

**Location**: `src/agents/generator_agents.py:573`

### Purpose

Conditionally generates Apex controllers when server-side functionality is required, ensuring seamless integration with the JavaScript controller.

### Key Features

#### Conditional Logic

```python
# Skip if no Apex patterns or dependencies are found
if not chunks.get("primary_chunks", {}).get("apex_dependencies"):
    return Command(update={"generated_apex": None}, goto="lwc_finalizer")
```

#### JavaScript-Aware Backend

- **Method Signature Alignment**: Apex methods match JavaScript wire/imperative calls
- **Data Structure Consistency**: Return types align with JavaScript expectations
- **Error Handling Integration**: Apex errors properly bubble to JavaScript

#### Context Analysis

````python
apex_context = []

# Add generated JS for reference
if generated_js:
    apex_context.append(
        f"Generated JS Controller:\n```javascript\n{generated_js}\n```\n"
    )

# Add Apex dependency patterns
if chunks.get("primary_chunks", {}).get("apex_dependencies"):
    patterns = []
    for chunk in chunks["primary_chunks"]["apex_dependencies"]:
        patterns.append(chunk.page_content)
    apex_context.append("Apex Implementation Patterns:\n" + "\n\n".join(patterns))
````

### Apex Generation Patterns

#### LWC-Compatible Methods

```apex
public with sharing class ComponentController {
    @AuraEnabled(cacheable=true)
    public static List<SObject> getData() {
        // Implementation that matches JavaScript wire expectations
    }

    @AuraEnabled
    public static String performAction(String actionData) {
        // Imperative method matching JavaScript calls
    }
}
```

#### Integration Considerations

- **@AuraEnabled Annotations**: Proper cacheable settings
- **Security**: `with sharing` enforcement
- **Error Handling**: User-friendly error messages for LWC consumption
- **Governor Limits**: Bulkification and efficient SOQL

### Stage Transition

```python
return Command(
    update={"generated_apex": response.content},
    goto="lwc_generator"
)
```

## Stage 4: Component Finalization

### Agent: `generate_lwc_code`

**Location**: `src/agents/generator_agents.py:686`

### Purpose

Assembles all generated components into a complete, deployable LWC implementation with final validation and formatting.

### Key Features

#### Component Assembly

```python
# Get all generated components
generated_html = state.get("generated_html")
generated_js = state.get("generated_js")
generated_apex = state.get("generated_apex")

# Format component sections
components_section = ""
if generated_html:
    components_section += "HTML Template:\n-------------\n" + generated_html + "\n\n"
if generated_js:
    components_section += "JavaScript Controller:\n-------------------\n" + generated_js + "\n\n"
if generated_apex:
    components_section += "Apex Controller:\n----------------\n" + generated_apex + "\n\n"
```

#### Final Validation

- **Component Consistency**: Ensures all layers work together
- **Carbon Design Compliance**: Validates design system adherence
- **Implementation Quality**: Reviews patterns and best practices

#### Output Formatting

````python
# Format as a complete chat message
message_content = "Here's the generated LWC implementation:\n\n"

if generated_html:
    message_content += "HTML Template:\n```html\n" + generated_html + "\n```\n\n"
if generated_js:
    message_content += "JavaScript Controller:\n```javascript\n" + generated_js + "\n```\n\n"
if generated_apex:
    message_content += "Apex Controller:\n```apex\n" + generated_apex + "\n```\n\n"

return {
    "messages": [{"role": "assistant", "content": message_content}],
    "lwc_code": {
        "html": generated_html,
        "js": generated_js,
        "apex_dependencies": generated_apex,
    },
    "current_agent": "end",
}
````

## Modification Pipeline

The system also includes a parallel modification pipeline for updating existing LWC components:

### Modification Stages

1. **HTML Modification** (`modify_lwc_html`) → `js_modifier`
2. **JavaScript Modification** (`modify_lwc_js`) → `apex_modifier`
3. **Apex Modification** (`modify_lwc_apex`) → `lwc_modifier`
4. **Final Polish** (`process_lwc_modification`) → `end`

### Modification Strategy

#### Targeted Changes

- **Minimal Modifications**: Only changes what's necessary
- **Structure Preservation**: Maintains existing component architecture
- **Pattern Consistency**: Follows established coding patterns

#### Context Awareness

````python
# Example from modify_lwc_js
js_context = []

# Add modified HTML for reference
if modified_html:
    js_context.append(
        f"Modified HTML Template:\n```html\n{modified_html}\n```\n"
    )

# Add existing JS controller
if lwc_code.get("js"):
    js_context.append(
        f"Current JS Controller:\n```javascript\n{js_content}\n```\n"
    )
````

## Integration with System Architecture

### Workflow Integration

The LWC Generation Pipeline integrates with the overall agent system through:

```python
# From src/core/graph.py
workflow.add_node("lwc_html_generator", generate_lwc_html)
workflow.add_node("lwc_js_generator", generate_lwc_js)
workflow.add_node("lwc_apex_generator", generate_lwc_apex)
workflow.add_node("lwc_generator", generate_lwc_code)
```

### Retrieval Integration

- **Pattern Retrieval**: Leverages the retrieval system for Carbon patterns and LWC examples
- **Context Management**: Uses `ContextManager` for token optimization
- **Chunk Processing**: Processes retrieved code chunks for pattern analysis

### State Management

```python
# State updates flow through the pipeline
state_updates = {
    "generated_html": "HTML template from stage 1",
    "generated_js": "JavaScript controller from stage 2",
    "generated_apex": "Apex controller from stage 3",
    "lwc_code": {
        "html": "Final HTML",
        "js": "Final JavaScript",
        "apex_dependencies": "Final Apex"
    }
}
```

## Quality Assurance Features

### Carbon Design System Compliance

- **Pattern Validation**: Ensures components follow Carbon DS guidelines
- **Accessibility**: Implements proper ARIA attributes and semantic HTML
- **Responsive Design**: Uses Carbon's responsive patterns

### Salesforce Best Practices

- **Security**: Proper data binding and sanitization
- **Performance**: Efficient event handling and data management
- **Governor Limits**: Apex code respects platform limitations

### Code Quality

- **Consistency**: Maintains naming conventions across layers
- **Documentation**: Includes appropriate comments and documentation
- **Error Handling**: Comprehensive error management across all layers

## Usage Patterns

### Typical Generation Flow

1. **Query Analysis**: User requests LWC component creation
2. **Retrieval**: System retrieves relevant patterns and examples
3. **HTML Generation**: Creates responsive, accessible HTML template
4. **JS Generation**: Builds controller with proper Lightning integration
5. **Apex Generation**: Adds server-side logic if needed
6. **Finalization**: Assembles complete component for deployment

### Modification Flow

1. **Current State Analysis**: Understands existing component structure
2. **Change Planning**: Identifies minimal necessary modifications
3. **Layer-by-Layer Updates**: Modifies HTML, JS, and Apex as needed
4. **Integration Validation**: Ensures all layers remain compatible
5. **Final Assembly**: Delivers updated component package

The LWC Generation Pipeline represents a sophisticated approach to Lightning Web Component development, combining the expertise of specialized agents with the coordination capabilities of modern AI orchestration frameworks to deliver production-ready Salesforce components.
