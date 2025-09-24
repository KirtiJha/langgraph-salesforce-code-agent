// API Explorer functionality for ISC-CodeConnect documentation site

document.addEventListener('DOMContentLoaded', function() {
    initAPIExplorer();
    initRequestBuilder();
    initResponseViewer();
    initCodeGenerator();
    initAPIDocumentation();
});

// API Explorer initialization
function initAPIExplorer() {
    const apiExplorer = document.getElementById('api-explorer');
    if (!apiExplorer) return;

    // Load API endpoints
    loadAPIEndpoints();
    
    // Initialize tabs
    initAPIMethods();
    
    // Initialize authentication
    initAPIAuth();
    
    // Initialize try-it functionality
    initTryItOut();
}

// Load and display API endpoints
function loadAPIEndpoints() {
    const endpoints = [
        {
            path: '/api/v1/generate/code',
            method: 'POST',
            summary: 'Generate Salesforce code from natural language',
            description: 'Transform natural language descriptions into production-ready Salesforce code including Apex classes, triggers, and Lightning components.',
            parameters: [
                {
                    name: 'prompt',
                    type: 'string',
                    required: true,
                    description: 'Natural language description of the code to generate',
                    example: 'Create an Apex class to manage Account records with validation'
                },
                {
                    name: 'code_type',
                    type: 'string',
                    required: false,
                    description: 'Specific type of code to generate',
                    enum: ['apex_class', 'trigger', 'lwc', 'visualforce', 'flow'],
                    example: 'apex_class'
                },
                {
                    name: 'context',
                    type: 'object',
                    required: false,
                    description: 'Additional context for code generation',
                    properties: {
                        org_metadata: 'Salesforce org metadata',
                        existing_code: 'Related existing code',
                        requirements: 'Specific requirements or constraints'
                    }
                }
            ],
            responses: {
                200: {
                    description: 'Successfully generated code',
                    example: {
                        code: 'public class AccountManager { ... }',
                        language: 'apex',
                        explanation: 'Generated AccountManager class with CRUD operations',
                        test_class: 'AccountManagerTest.cls',
                        documentation: 'Generated documentation'
                    }
                }
            }
        },
        {
            path: '/api/v1/analyze/code',
            method: 'POST',
            summary: 'Analyze existing Salesforce code',
            description: 'Analyze existing code for improvements, security issues, performance optimizations, and best practices compliance.',
            parameters: [
                {
                    name: 'code',
                    type: 'string',
                    required: true,
                    description: 'The code to analyze',
                    example: 'public class MyClass { ... }'
                },
                {
                    name: 'analysis_type',
                    type: 'array',
                    required: false,
                    description: 'Types of analysis to perform',
                    items: ['security', 'performance', 'best_practices', 'complexity'],
                    example: ['security', 'best_practices']
                }
            ],
            responses: {
                200: {
                    description: 'Analysis results',
                    example: {
                        score: 85,
                        issues: [],
                        suggestions: [],
                        complexity: 'Medium',
                        security_score: 92
                    }
                }
            }
        },
        {
            path: '/api/v1/test/generate',
            method: 'POST',
            summary: 'Generate test classes',
            description: 'Automatically generate comprehensive test classes for Apex code with high coverage.',
            parameters: [
                {
                    name: 'source_code',
                    type: 'string',
                    required: true,
                    description: 'Source code to generate tests for'
                },
                {
                    name: 'coverage_target',
                    type: 'integer',
                    required: false,
                    description: 'Target code coverage percentage',
                    minimum: 75,
                    maximum: 100,
                    example: 90
                }
            ]
        },
        {
            path: '/api/v1/documentation/generate',
            method: 'POST',
            summary: 'Generate documentation',
            description: 'Create comprehensive documentation for your Salesforce codebase.',
            parameters: [
                {
                    name: 'code_files',
                    type: 'array',
                    required: true,
                    description: 'Array of code files to document'
                },
                {
                    name: 'format',
                    type: 'string',
                    required: false,
                    description: 'Documentation format',
                    enum: ['markdown', 'html', 'pdf'],
                    example: 'markdown'
                }
            ]
        },
        {
            path: '/api/v1/deploy/validate',
            method: 'POST',
            summary: 'Validate deployment',
            description: 'Validate code before deployment to Salesforce org.',
            parameters: [
                {
                    name: 'code_package',
                    type: 'object',
                    required: true,
                    description: 'Package containing code to validate'
                },
                {
                    name: 'target_org',
                    type: 'string',
                    required: true,
                    description: 'Target Salesforce org identifier'
                }
            ]
        }
    ];

    displayAPIEndpoints(endpoints);
}

function displayAPIEndpoints(endpoints) {
    const container = document.getElementById('api-endpoints');
    if (!container) return;

    const html = endpoints.map((endpoint, index) => `
        <div class="api-endpoint" data-method="${endpoint.method}" data-index="${index}">
            <div class="endpoint-header" onclick="toggleEndpoint(${index})">
                <div class="endpoint-method ${endpoint.method.toLowerCase()}">${endpoint.method}</div>
                <div class="endpoint-path">${endpoint.path}</div>
                <div class="endpoint-summary">${endpoint.summary}</div>
                <div class="endpoint-toggle">
                    <i class="fas fa-chevron-down"></i>
                </div>
            </div>
            
            <div class="endpoint-content" id="endpoint-${index}">
                <div class="endpoint-description">
                    <p>${endpoint.description}</p>
                </div>
                
                <div class="endpoint-section">
                    <h4>Parameters</h4>
                    <div class="parameters-table">
                        ${endpoint.parameters ? endpoint.parameters.map(param => `
                            <div class="parameter-row">
                                <div class="param-name">
                                    <code>${param.name}</code>
                                    ${param.required ? '<span class="required">*</span>' : ''}
                                </div>
                                <div class="param-type">${param.type}</div>
                                <div class="param-description">${param.description}</div>
                            </div>
                        `).join('') : '<p>No parameters required</p>'}
                    </div>
                </div>
                
                <div class="endpoint-section">
                    <h4>Try it out</h4>
                    <div class="try-it-section" id="try-it-${index}">
                        ${generateTryItForm(endpoint, index)}
                    </div>
                </div>
                
                <div class="endpoint-section">
                    <h4>Example Response</h4>
                    <div class="response-example">
                        <pre><code class="language-json">${JSON.stringify(endpoint.responses?.[200]?.example || {}, null, 2)}</code></pre>
                    </div>
                </div>
                
                <div class="endpoint-section">
                    <h4>Code Examples</h4>
                    <div class="code-examples">
                        ${generateCodeExamples(endpoint)}
                    </div>
                </div>
            </div>
        </div>
    `).join('');

    container.innerHTML = html;
    
    // Initialize syntax highlighting
    if (typeof hljs !== 'undefined') {
        hljs.highlightAll();
    }
}

function generateTryItForm(endpoint, index) {
    if (!endpoint.parameters || endpoint.parameters.length === 0) {
        return `
            <button class="btn btn-primary" onclick="executeRequest(${index})">
                Send Request
            </button>
        `;
    }

    const formFields = endpoint.parameters.map(param => {
        if (param.type === 'string') {
            if (param.name === 'code' || param.name === 'source_code') {
                return `
                    <div class="form-group">
                        <label for="${param.name}-${index}">${param.name} ${param.required ? '*' : ''}</label>
                        <textarea 
                            id="${param.name}-${index}" 
                            name="${param.name}"
                            placeholder="${param.example || param.description}"
                            rows="6"
                            ${param.required ? 'required' : ''}
                        ></textarea>
                    </div>
                `;
            } else {
                return `
                    <div class="form-group">
                        <label for="${param.name}-${index}">${param.name} ${param.required ? '*' : ''}</label>
                        <input 
                            type="text" 
                            id="${param.name}-${index}" 
                            name="${param.name}"
                            placeholder="${param.example || param.description}"
                            ${param.required ? 'required' : ''}
                        />
                    </div>
                `;
            }
        } else if (param.type === 'integer') {
            return `
                <div class="form-group">
                    <label for="${param.name}-${index}">${param.name} ${param.required ? '*' : ''}</label>
                    <input 
                        type="number" 
                        id="${param.name}-${index}" 
                        name="${param.name}"
                        placeholder="${param.example || param.description}"
                        min="${param.minimum || 0}"
                        max="${param.maximum || 100}"
                        ${param.required ? 'required' : ''}
                    />
                </div>
            `;
        } else if (param.enum) {
            return `
                <div class="form-group">
                    <label for="${param.name}-${index}">${param.name} ${param.required ? '*' : ''}</label>
                    <select id="${param.name}-${index}" name="${param.name}" ${param.required ? 'required' : ''}>
                        <option value="">Select ${param.name}</option>
                        ${param.enum.map(option => `
                            <option value="${option}" ${option === param.example ? 'selected' : ''}>${option}</option>
                        `).join('')}
                    </select>
                </div>
            `;
        } else {
            return `
                <div class="form-group">
                    <label for="${param.name}-${index}">${param.name} ${param.required ? '*' : ''}</label>
                    <textarea 
                        id="${param.name}-${index}" 
                        name="${param.name}"
                        placeholder="JSON object: ${param.description}"
                        rows="3"
                        ${param.required ? 'required' : ''}
                    ></textarea>
                </div>
            `;
        }
    }).join('');

    return `
        <form class="try-it-form" onsubmit="executeRequest(${index}, event)">
            ${formFields}
            <div class="form-actions">
                <button type="submit" class="btn btn-primary">
                    <i class="fas fa-play"></i> Send Request
                </button>
                <button type="button" class="btn btn-outline" onclick="clearForm(${index})">
                    <i class="fas fa-undo"></i> Clear
                </button>
            </div>
        </form>
        
        <div class="response-container" id="response-${index}" style="display: none;">
            <h5>Response</h5>
            <div class="response-headers" id="response-headers-${index}"></div>
            <div class="response-body" id="response-body-${index}"></div>
        </div>
    `;
}

function generateCodeExamples(endpoint) {
    const examples = {
        javascript: `// JavaScript/Node.js
const response = await fetch('${endpoint.path}', {
    method: '${endpoint.method}',
    headers: {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer YOUR_API_KEY'
    },
    body: JSON.stringify({
        // Request parameters
    })
});

const data = await response.json();
console.log(data);`,
        
        python: `# Python
import requests

url = "${endpoint.path}"
headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer YOUR_API_KEY"
}
data = {
    # Request parameters
}

response = requests.${endpoint.method.toLowerCase()}(url, headers=headers, json=data)
result = response.json()
print(result)`,
        
        curl: `# cURL
curl -X ${endpoint.method} "${endpoint.path}" \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer YOUR_API_KEY" \\
  -d '{
    // Request parameters
  }'`
    };

    return `
        <div class="code-example-tabs">
            <div class="tab-nav">
                <button class="tab-btn active" onclick="switchCodeExample(this, 'javascript')">JavaScript</button>
                <button class="tab-btn" onclick="switchCodeExample(this, 'python')">Python</button>
                <button class="tab-btn" onclick="switchCodeExample(this, 'curl')">cURL</button>
            </div>
            
            <div class="tab-content">
                <div class="code-example active" data-lang="javascript">
                    <pre><code class="language-javascript">${examples.javascript}</code></pre>
                </div>
                <div class="code-example" data-lang="python">
                    <pre><code class="language-python">${examples.python}</code></pre>
                </div>
                <div class="code-example" data-lang="curl">
                    <pre><code class="language-bash">${examples.curl}</code></pre>
                </div>
            </div>
        </div>
    `;
}

function toggleEndpoint(index) {
    const content = document.getElementById(`endpoint-${index}`);
    const header = content.previousElementSibling;
    const icon = header.querySelector('.endpoint-toggle i');
    
    if (content.style.display === 'block') {
        content.style.display = 'none';
        icon.style.transform = 'rotate(0deg)';
    } else {
        // Close all other endpoints
        document.querySelectorAll('.endpoint-content').forEach(el => {
            el.style.display = 'none';
        });
        document.querySelectorAll('.endpoint-toggle i').forEach(el => {
            el.style.transform = 'rotate(0deg)';
        });
        
        content.style.display = 'block';
        icon.style.transform = 'rotate(180deg)';
    }
}

function executeRequest(index, event) {
    if (event) {
        event.preventDefault();
    }

    const form = document.querySelector(`#try-it-${index} form`);
    const responseContainer = document.getElementById(`response-${index}`);
    const responseHeaders = document.getElementById(`response-headers-${index}`);
    const responseBody = document.getElementById(`response-body-${index}`);

    // Show loading state
    const submitBtn = form ? form.querySelector('button[type="submit"]') : null;
    if (submitBtn) {
        submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Sending...';
        submitBtn.disabled = true;
    }

    // Simulate API call
    setTimeout(() => {
        const mockResponse = generateMockAPIResponse(index);
        
        // Display response
        if (responseHeaders) {
            responseHeaders.innerHTML = `
                <div class="response-status ${mockResponse.status >= 200 && mockResponse.status < 300 ? 'success' : 'error'}">
                    ${mockResponse.status} ${mockResponse.statusText}
                </div>
                <div class="response-time">${mockResponse.responseTime}ms</div>
            `;
        }

        if (responseBody) {
            responseBody.innerHTML = `
                <pre><code class="language-json">${JSON.stringify(mockResponse.data, null, 2)}</code></pre>
            `;
        }

        if (responseContainer) {
            responseContainer.style.display = 'block';
        }

        // Restore button state
        if (submitBtn) {
            submitBtn.innerHTML = '<i class="fas fa-play"></i> Send Request';
            submitBtn.disabled = false;
        }

        // Highlight syntax
        if (typeof hljs !== 'undefined') {
            hljs.highlightAll();
        }
    }, 1000 + Math.random() * 1000);
}

function generateMockAPIResponse(endpointIndex) {
    const responses = [
        {
            status: 200,
            statusText: 'OK',
            responseTime: 245,
            data: {
                code: `public class AccountManager {
    @AuraEnabled(cacheable=true)
    public static List<Account> getTopAccounts(Integer limitCount) {
        return [
            SELECT Id, Name, AnnualRevenue, Industry
            FROM Account 
            WHERE AnnualRevenue != null 
            ORDER BY AnnualRevenue DESC 
            LIMIT :limitCount
        ];
    }
    
    @AuraEnabled
    public static void updateAccount(Account account) {
        try {
            update account;
        } catch (Exception e) {
            throw new AuraHandledException(e.getMessage());
        }
    }
}`,
                language: 'apex',
                explanation: 'Generated AccountManager class with cacheable query method and update functionality with proper error handling.',
                test_class: 'AccountManagerTest.cls',
                documentation: 'Complete API documentation generated',
                metadata: {
                    complexity: 'Medium',
                    estimated_coverage: '95%',
                    best_practices_score: 92
                }
            }
        },
        {
            status: 200,
            statusText: 'OK',
            responseTime: 189,
            data: {
                score: 87,
                issues: [
                    {
                        type: 'performance',
                        severity: 'medium',
                        message: 'Consider using Database.query() for dynamic SOQL',
                        line: 15
                    }
                ],
                suggestions: [
                    {
                        type: 'best_practice',
                        message: 'Add null checks for input parameters',
                        code_example: 'if (limitCount == null || limitCount <= 0) { limitCount = 10; }'
                    }
                ],
                complexity: 'Medium',
                security_score: 94,
                performance_score: 82
            }
        }
    ];

    return responses[Math.min(endpointIndex, responses.length - 1)];
}

function clearForm(index) {
    const form = document.querySelector(`#try-it-${index} form`);
    if (form) {
        form.reset();
    }
    
    const responseContainer = document.getElementById(`response-${index}`);
    if (responseContainer) {
        responseContainer.style.display = 'none';
    }
}

function switchCodeExample(button, language) {
    const container = button.closest('.code-example-tabs');
    const tabs = container.querySelectorAll('.tab-btn');
    const examples = container.querySelectorAll('.code-example');
    
    // Update tab buttons
    tabs.forEach(tab => tab.classList.remove('active'));
    button.classList.add('active');
    
    // Update code examples
    examples.forEach(example => {
        example.classList.remove('active');
        if (example.dataset.lang === language) {
            example.classList.add('active');
        }
    });
}

// Initialize API methods tabs
function initAPIMethods() {
    const methodTabs = document.querySelectorAll('.api-method-tab');
    
    methodTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const method = tab.dataset.method;
            filterEndpointsByMethod(method);
            
            // Update active tab
            methodTabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
        });
    });
}

function filterEndpointsByMethod(method) {
    const endpoints = document.querySelectorAll('.api-endpoint');
    
    endpoints.forEach(endpoint => {
        if (method === 'all' || endpoint.dataset.method === method) {
            endpoint.style.display = 'block';
        } else {
            endpoint.style.display = 'none';
        }
    });
}

// Initialize authentication section
function initAPIAuth() {
    const authSection = document.getElementById('api-auth');
    if (!authSection) return;

    const authHTML = `
        <div class="auth-content">
            <h3>Authentication</h3>
            <p>ISC-CodeConnect API uses Bearer token authentication. Include your API key in the Authorization header:</p>
            
            <div class="auth-example">
                <pre><code class="language-http">Authorization: Bearer YOUR_API_KEY</code></pre>
            </div>
            
            <div class="auth-form">
                <h4>API Key Setup</h4>
                <div class="form-group">
                    <label for="api-key-input">Enter your API key:</label>
                    <div class="input-group">
                        <input type="password" id="api-key-input" placeholder="sk-xxxxxxxxxxxxxxxxxxxxxxxx">
                        <button class="btn btn-outline" onclick="toggleAPIKeyVisibility()">
                            <i class="fas fa-eye"></i>
                        </button>
                        <button class="btn btn-primary" onclick="saveAPIKey()">
                            Save
                        </button>
                    </div>
                </div>
                <p class="auth-note">
                    <i class="fas fa-info-circle"></i>
                    Your API key is stored locally and never transmitted to external servers.
                </p>
            </div>
            
            <div class="auth-status" id="auth-status" style="display: none;">
                <i class="fas fa-check-circle"></i>
                API key configured successfully
            </div>
        </div>
    `;

    authSection.innerHTML = authHTML;
}

function toggleAPIKeyVisibility() {
    const input = document.getElementById('api-key-input');
    const icon = document.querySelector('.input-group button i');
    
    if (input.type === 'password') {
        input.type = 'text';
        icon.className = 'fas fa-eye-slash';
    } else {
        input.type = 'password';
        icon.className = 'fas fa-eye';
    }
}

function saveAPIKey() {
    const input = document.getElementById('api-key-input');
    const status = document.getElementById('auth-status');
    
    if (input.value.trim()) {
        localStorage.setItem('isc_api_key', input.value.trim());
        status.style.display = 'block';
        
        setTimeout(() => {
            status.style.display = 'none';
        }, 3000);
    }
}

// Initialize try-it functionality
function initTryItOut() {
    // Load saved API key if available
    const savedAPIKey = localStorage.getItem('isc_api_key');
    if (savedAPIKey) {
        const input = document.getElementById('api-key-input');
        if (input) {
            input.value = savedAPIKey;
        }
    }
}

// Request builder functionality
function initRequestBuilder() {
    const requestBuilder = document.getElementById('request-builder');
    if (!requestBuilder) return;

    // Initialize request builder UI
    const builderHTML = `
        <div class="request-builder-content">
            <h3>Request Builder</h3>
            <div class="builder-form">
                <div class="form-row">
                    <div class="form-group">
                        <label>Method</label>
                        <select id="request-method">
                            <option value="GET">GET</option>
                            <option value="POST" selected>POST</option>
                            <option value="PUT">PUT</option>
                            <option value="DELETE">DELETE</option>
                        </select>
                    </div>
                    <div class="form-group flex-grow">
                        <label>URL</label>
                        <input type="text" id="request-url" value="/api/v1/generate/code" placeholder="Enter API endpoint">
                    </div>
                </div>
                
                <div class="builder-tabs">
                    <button class="tab-btn active" onclick="switchBuilderTab(this, 'headers')">Headers</button>
                    <button class="tab-btn" onclick="switchBuilderTab(this, 'body')">Body</button>
                    <button class="tab-btn" onclick="switchBuilderTab(this, 'auth')">Auth</button>
                </div>
                
                <div class="tab-content">
                    <div class="tab-panel active" data-tab="headers">
                        <div class="key-value-editor" id="headers-editor">
                            <div class="key-value-row">
                                <input type="text" placeholder="Header name" value="Content-Type">
                                <input type="text" placeholder="Header value" value="application/json">
                                <button onclick="removeKeyValueRow(this)"><i class="fas fa-times"></i></button>
                            </div>
                        </div>
                        <button class="btn btn-outline btn-sm" onclick="addHeaderRow()">
                            <i class="fas fa-plus"></i> Add Header
                        </button>
                    </div>
                    
                    <div class="tab-panel" data-tab="body">
                        <div class="body-type-selector">
                            <label>
                                <input type="radio" name="body-type" value="json" checked>
                                JSON
                            </label>
                            <label>
                                <input type="radio" name="body-type" value="form">
                                Form Data
                            </label>
                            <label>
                                <input type="radio" name="body-type" value="raw">
                                Raw
                            </label>
                        </div>
                        <textarea id="request-body" rows="10" placeholder="Enter request body (JSON)">
{
  "prompt": "Create an Apex class to manage Account records",
  "code_type": "apex_class",
  "context": {
    "requirements": "Include CRUD operations and validation"
  }
}</textarea>
                    </div>
                    
                    <div class="tab-panel" data-tab="auth">
                        <div class="auth-type-selector">
                            <label>
                                <input type="radio" name="auth-type" value="bearer" checked>
                                Bearer Token
                            </label>
                            <label>
                                <input type="radio" name="auth-type" value="basic">
                                Basic Auth
                            </label>
                            <label>
                                <input type="radio" name="auth-type" value="none">
                                No Auth
                            </label>
                        </div>
                        <input type="text" id="auth-token" placeholder="Enter your API key">
                    </div>
                </div>
                
                <div class="builder-actions">
                    <button class="btn btn-primary" onclick="sendBuiltRequest()">
                        <i class="fas fa-paper-plane"></i> Send Request
                    </button>
                    <button class="btn btn-outline" onclick="generateCode()">
                        <i class="fas fa-code"></i> Generate Code
                    </button>
                    <button class="btn btn-outline" onclick="saveRequest()">
                        <i class="fas fa-bookmark"></i> Save
                    </button>
                </div>
            </div>
        </div>
    `;

    requestBuilder.innerHTML = builderHTML;
}

function switchBuilderTab(button, tabName) {
    const container = button.closest('.request-builder-content');
    const tabs = container.querySelectorAll('.tab-btn');
    const panels = container.querySelectorAll('.tab-panel');
    
    tabs.forEach(tab => tab.classList.remove('active'));
    panels.forEach(panel => panel.classList.remove('active'));
    
    button.classList.add('active');
    container.querySelector(`[data-tab="${tabName}"]`).classList.add('active');
}

function addHeaderRow() {
    const editor = document.getElementById('headers-editor');
    const row = document.createElement('div');
    row.className = 'key-value-row';
    row.innerHTML = `
        <input type="text" placeholder="Header name">
        <input type="text" placeholder="Header value">
        <button onclick="removeKeyValueRow(this)"><i class="fas fa-times"></i></button>
    `;
    editor.appendChild(row);
}

function removeKeyValueRow(button) {
    button.parentElement.remove();
}

function sendBuiltRequest() {
    // Implementation for sending the built request
    showToast('Request sent! (Demo mode)', 'success');
}

function generateCode() {
    // Implementation for generating code from the request
    showToast('Code generation feature coming soon!', 'info');
}

function saveRequest() {
    // Implementation for saving the request
    showToast('Request saved!', 'success');
}

// Response viewer functionality
function initResponseViewer() {
    // Response viewer is already handled in the executeRequest function
}

// Code generator functionality
function initCodeGenerator() {
    const codeGenSection = document.getElementById('code-generator');
    if (!codeGenSection) return;

    // Implementation for automatic code generation from API responses
}

// API documentation initialization
function initAPIDocumentation() {
    // Add interactive features to API documentation
    const docSections = document.querySelectorAll('.api-doc-section');
    
    docSections.forEach(section => {
        const header = section.querySelector('.doc-section-header');
        if (header) {
            header.addEventListener('click', () => {
                section.classList.toggle('collapsed');
            });
        }
    });
}
