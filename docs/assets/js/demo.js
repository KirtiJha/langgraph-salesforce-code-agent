// Demo functionality for ISC-CodeConnect documentation site

document.addEventListener('DOMContentLoaded', function() {
    initLiveDemo();
    initCodeComparison();
    initInteractiveTerminal();
    initArchitectureDiagram();
    initPerformanceMetrics();
    initFeatureShowcase();
});

// Live demo functionality
function initLiveDemo() {
    const demoContainer = document.getElementById('live-demo');
    if (!demoContainer) return;

    const inputTextarea = document.getElementById('demo-input');
    const outputContainer = document.getElementById('demo-output');
    const generateBtn = document.getElementById('generate-btn');
    const loadingIndicator = document.getElementById('demo-loading');

    if (generateBtn && inputTextarea && outputContainer) {
        generateBtn.addEventListener('click', () => {
            const userInput = inputTextarea.value.trim();
            if (!userInput) {
                showDemoError('Please enter a description for the code you want to generate.');
                return;
            }
            
            generateCode(userInput);
        });

        // Add some example prompts
        addExamplePrompts();
    }
}

function generateCode(prompt) {
    const outputContainer = document.getElementById('demo-output');
    const loadingIndicator = document.getElementById('demo-loading');
    const generateBtn = document.getElementById('generate-btn');

    // Show loading state
    if (loadingIndicator) loadingIndicator.style.display = 'block';
    if (generateBtn) {
        generateBtn.disabled = true;
        generateBtn.textContent = 'Generating...';
    }

    // Simulate API call delay
    setTimeout(() => {
        const mockResponse = generateMockCode(prompt);
        displayGeneratedCode(mockResponse);
        
        // Hide loading state
        if (loadingIndicator) loadingIndicator.style.display = 'none';
        if (generateBtn) {
            generateBtn.disabled = false;
            generateBtn.textContent = 'Generate Code';
        }
    }, 2000 + Math.random() * 1000); // Random delay between 2-3 seconds
}

function generateMockCode(prompt) {
    const codeExamples = {
        'apex class': {
            language: 'apex',
            code: `public class AccountManager {
    
    @AuraEnabled(cacheable=true)
    public static List<Account> getTopAccounts(Integer limitCount) {
        return [
            SELECT Id, Name, AnnualRevenue, Industry, Type
            FROM Account 
            WHERE AnnualRevenue != null 
            ORDER BY AnnualRevenue DESC 
            LIMIT :limitCount
        ];
    }
    
    @AuraEnabled
    public static void updateAccountRevenue(Id accountId, Decimal newRevenue) {
        try {
            Account acc = new Account(
                Id = accountId,
                AnnualRevenue = newRevenue
            );
            update acc;
        } catch (Exception e) {
            throw new AuraHandledException('Error updating account: ' + e.getMessage());
        }
    }
    
    public static void validateAccountData(List<Account> accounts) {
        for (Account acc : accounts) {
            if (String.isBlank(acc.Name)) {
                acc.addError('Account name is required');
            }
            if (acc.AnnualRevenue != null && acc.AnnualRevenue < 0) {
                acc.addError('Annual revenue cannot be negative');
            }
        }
    }
}`,
            explanation: 'Generated a comprehensive AccountManager class with cacheable methods for Lightning components, error handling, and data validation.'
        },
        'lightning component': {
            language: 'javascript',
            code: `import { LightningElement, api, track, wire } from 'lwc';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';
import getTopAccounts from '@salesforce/apex/AccountManager.getTopAccounts';
import updateAccountRevenue from '@salesforce/apex/AccountManager.updateAccountRevenue';

export default class AccountList extends LightningElement {
    @api recordLimit = 10;
    @track accounts = [];
    @track isLoading = false;
    @track error;

    columns = [
        { label: 'Account Name', fieldName: 'Name', type: 'text' },
        { label: 'Industry', fieldName: 'Industry', type: 'text' },
        { label: 'Annual Revenue', fieldName: 'AnnualRevenue', type: 'currency' },
        { 
            type: 'action', 
            typeAttributes: { 
                rowActions: [
                    { label: 'Edit', name: 'edit' },
                    { label: 'View', name: 'view' }
                ] 
            } 
        }
    ];

    @wire(getTopAccounts, { limitCount: '$recordLimit' })
    wiredAccounts({ error, data }) {
        if (data) {
            this.accounts = data;
            this.error = undefined;
        } else if (error) {
            this.error = error;
            this.accounts = [];
            this.showErrorToast('Error loading accounts');
        }
    }

    handleRowAction(event) {
        const actionName = event.detail.action.name;
        const row = event.detail.row;
        
        switch (actionName) {
            case 'edit':
                this.editAccount(row);
                break;
            case 'view':
                this.viewAccount(row);
                break;
        }
    }

    editAccount(account) {
        // Navigate to edit page or open modal
        this[NavigationMixin.Navigate]({
            type: 'standard__recordPage',
            attributes: {
                recordId: account.Id,
                actionName: 'edit'
            }
        });
    }

    showErrorToast(message) {
        const event = new ShowToastEvent({
            title: 'Error',
            message: message,
            variant: 'error'
        });
        this.dispatchEvent(event);
    }
}`,
            explanation: 'Created a Lightning Web Component for displaying and managing account data with proper error handling and user interactions.'
        },
        'trigger': {
            language: 'apex',
            code: `trigger AccountTrigger on Account (before insert, before update, after insert, after update) {
    
    if (Trigger.isBefore) {
        if (Trigger.isInsert || Trigger.isUpdate) {
            AccountTriggerHandler.validateAccountData(Trigger.new);
            AccountTriggerHandler.setAccountDefaults(Trigger.new);
        }
    }
    
    if (Trigger.isAfter) {
        if (Trigger.isInsert) {
            AccountTriggerHandler.createDefaultOpportunity(Trigger.new);
            AccountTriggerHandler.sendWelcomeEmail(Trigger.new);
        }
        
        if (Trigger.isUpdate) {
            AccountTriggerHandler.updateRelatedContacts(
                Trigger.new, 
                Trigger.oldMap
            );
        }
    }
}

public class AccountTriggerHandler {
    
    public static void validateAccountData(List<Account> accounts) {
        for (Account acc : accounts) {
            if (String.isBlank(acc.Name)) {
                acc.addError('Account name is required');
            }
            
            if (acc.AnnualRevenue != null && acc.AnnualRevenue < 0) {
                acc.AnnualRevenue.addError('Annual revenue cannot be negative');
            }
            
            if (String.isNotBlank(acc.Website) && !acc.Website.startsWith('http')) {
                acc.Website = 'https://' + acc.Website;
            }
        }
    }
    
    public static void setAccountDefaults(List<Account> accounts) {
        for (Account acc : accounts) {
            if (String.isBlank(acc.Type)) {
                acc.Type = 'Prospect';
            }
            
            if (String.isBlank(acc.Rating)) {
                acc.Rating = 'Cold';
            }
        }
    }
    
    public static void createDefaultOpportunity(List<Account> accounts) {
        List<Opportunity> oppsToInsert = new List<Opportunity>();
        
        for (Account acc : accounts) {
            if (acc.Type == 'Customer' || acc.Type == 'Partner') {
                Opportunity opp = new Opportunity(
                    Name = acc.Name + ' - Initial Opportunity',
                    AccountId = acc.Id,
                    StageName = 'Prospecting',
                    CloseDate = Date.today().addDays(30),
                    Type = 'New Customer'
                );
                oppsToInsert.add(opp);
            }
        }
        
        if (!oppsToInsert.isEmpty()) {
            insert oppsToInsert;
        }
    }
    
    public static void sendWelcomeEmail(List<Account> accounts) {
        // Implementation for sending welcome emails
        List<Messaging.SingleEmailMessage> emails = new List<Messaging.SingleEmailMessage>();
        
        for (Account acc : accounts) {
            if (String.isNotBlank(acc.PersonEmail)) {
                Messaging.SingleEmailMessage email = new Messaging.SingleEmailMessage();
                email.setToAddresses(new String[] { acc.PersonEmail });
                email.setSubject('Welcome to Our Partnership');
                email.setPlainTextBody('Thank you for partnering with us!');
                emails.add(email);
            }
        }
        
        if (!emails.isEmpty()) {
            Messaging.sendEmail(emails);
        }
    }
    
    public static void updateRelatedContacts(List<Account> newAccounts, Map<Id, Account> oldAccountMap) {
        List<Contact> contactsToUpdate = new List<Contact>();
        
        for (Account acc : newAccounts) {
            Account oldAccount = oldAccountMap.get(acc.Id);
            
            if (acc.BillingCity != oldAccount.BillingCity ||
                acc.BillingState != oldAccount.BillingState) {
                
                List<Contact> relatedContacts = [
                    SELECT Id, MailingCity, MailingState 
                    FROM Contact 
                    WHERE AccountId = :acc.Id
                ];
                
                for (Contact con : relatedContacts) {
                    con.MailingCity = acc.BillingCity;
                    con.MailingState = acc.BillingState;
                    contactsToUpdate.add(con);
                }
            }
        }
        
        if (!contactsToUpdate.isEmpty()) {
            update contactsToUpdate;
        }
    }
}`,
            explanation: 'Generated a comprehensive trigger with proper handler class following Salesforce best practices for maintainability and testing.'
        }
    };

    // Determine which example to use based on prompt keywords
    let selectedExample = codeExamples['apex class']; // default
    
    const lowerPrompt = prompt.toLowerCase();
    if (lowerPrompt.includes('component') || lowerPrompt.includes('lwc') || lowerPrompt.includes('lightning')) {
        selectedExample = codeExamples['lightning component'];
    } else if (lowerPrompt.includes('trigger')) {
        selectedExample = codeExamples['trigger'];
    }

    return {
        ...selectedExample,
        prompt: prompt,
        timestamp: new Date().toISOString()
    };
}

function displayGeneratedCode(response) {
    const outputContainer = document.getElementById('demo-output');
    if (!outputContainer) return;

    const html = `
        <div class="demo-result">
            <div class="demo-result-header">
                <h4>Generated Code</h4>
                <div class="demo-result-meta">
                    <span class="language-tag">${response.language}</span>
                    <button class="copy-code-btn" onclick="copyGeneratedCode()">
                        <i class="fas fa-copy"></i> Copy
                    </button>
                </div>
            </div>
            <div class="demo-result-explanation">
                <p><strong>AI Explanation:</strong> ${response.explanation}</p>
            </div>
            <div class="demo-result-code">
                <pre><code class="language-${response.language}">${escapeHtml(response.code)}</code></pre>
            </div>
            <div class="demo-result-actions">
                <button class="btn btn-primary" onclick="downloadCode('${response.language}')">
                    <i class="fas fa-download"></i> Download
                </button>
                <button class="btn btn-outline" onclick="shareCode()">
                    <i class="fas fa-share"></i> Share
                </button>
                <button class="btn btn-outline" onclick="improveCode()">
                    <i class="fas fa-magic"></i> Improve
                </button>
            </div>
        </div>
    `;

    outputContainer.innerHTML = html;
    
    // Re-highlight code
    if (typeof hljs !== 'undefined') {
        hljs.highlightAll();
    }
}

function addExamplePrompts() {
    const examplePrompts = [
        "Create an Apex class to manage Account records with SOQL queries",
        "Build a Lightning Web Component for displaying contact information",
        "Generate a trigger for the Opportunity object with validation rules",
        "Create a batch class to update account annual revenue",
        "Build a REST API endpoint for external system integration"
    ];

    const promptsContainer = document.getElementById('example-prompts');
    if (promptsContainer) {
        const html = examplePrompts.map(prompt => 
            `<button class="example-prompt" onclick="useExamplePrompt('${prompt}')">${prompt}</button>`
        ).join('');
        
        promptsContainer.innerHTML = `
            <h4>Try these examples:</h4>
            <div class="prompt-buttons">${html}</div>
        `;
    }
}

function useExamplePrompt(prompt) {
    const inputTextarea = document.getElementById('demo-input');
    if (inputTextarea) {
        inputTextarea.value = prompt;
        inputTextarea.focus();
    }
}

function copyGeneratedCode() {
    const codeElement = document.querySelector('.demo-result-code code');
    if (codeElement) {
        navigator.clipboard.writeText(codeElement.textContent).then(() => {
            const btn = document.querySelector('.copy-code-btn');
            const originalHTML = btn.innerHTML;
            btn.innerHTML = '<i class="fas fa-check"></i> Copied!';
            btn.classList.add('success');
            
            setTimeout(() => {
                btn.innerHTML = originalHTML;
                btn.classList.remove('success');
            }, 2000);
        });
    }
}

function downloadCode(language) {
    const codeElement = document.querySelector('.demo-result-code code');
    if (codeElement) {
        const code = codeElement.textContent;
        const extension = language === 'apex' ? '.cls' : language === 'javascript' ? '.js' : '.txt';
        const filename = `generated-code${extension}`;
        
        const blob = new Blob([code], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        a.click();
        URL.revokeObjectURL(url);
    }
}

function shareCode() {
    const codeElement = document.querySelector('.demo-result-code code');
    if (codeElement) {
        const code = codeElement.textContent;
        const shareData = {
            title: 'ISC-CodeConnect Generated Code',
            text: 'Check out this code generated by ISC-CodeConnect AI:',
            url: window.location.href
        };
        
        if (navigator.share) {
            navigator.share(shareData);
        } else {
            // Fallback to copying link
            navigator.clipboard.writeText(window.location.href);
            showToast('Link copied to clipboard!', 'success');
        }
    }
}

function improveCode() {
    showToast('Code improvement feature coming soon!', 'info');
}

// Code comparison functionality
function initCodeComparison() {
    const comparisonContainer = document.getElementById('code-comparison');
    if (!comparisonContainer) return;

    const beforeAfterExample = {
        before: `// Manual Salesforce Development - Time Consuming
public class AccountController {
    public List<Account> accounts;
    
    public AccountController() {
        // Inefficient query without proper filtering
        accounts = [SELECT Id, Name FROM Account];
    }
    
    public PageReference save() {
        try {
            update accounts;
        } catch (Exception e) {
            // Poor error handling
            ApexPages.addMessage(new ApexPages.Message(
                ApexPages.Severity.ERROR, 'Error occurred'));
        }
        return null;
    }
}`,
        after: `// AI-Generated Code - Optimized & Best Practices
public class AccountController {
    @AuraEnabled(cacheable=true)
    public static List<Account> getAccounts(String industry, Integer limitCount) {
        return [
            SELECT Id, Name, Industry, AnnualRevenue, Type
            FROM Account 
            WHERE Industry = :industry
            AND AnnualRevenue != null
            ORDER BY AnnualRevenue DESC 
            LIMIT :limitCount
        ];
    }
    
    @AuraEnabled
    public static String updateAccounts(List<Account> accounts) {
        try {
            Database.SaveResult[] results = Database.update(accounts, false);
            return processResults(results);
        } catch (Exception e) {
            throw new AuraHandledException('Update failed: ' + e.getMessage());
        }
    }
    
    private static String processResults(Database.SaveResult[] results) {
        Integer successCount = 0;
        List<String> errors = new List<String>();
        
        for (Database.SaveResult result : results) {
            if (result.isSuccess()) {
                successCount++;
            } else {
                for (Database.Error error : result.getErrors()) {
                    errors.add(error.getMessage());
                }
            }
        }
        
        return JSON.serialize(new Map<String, Object>{
            'success' => successCount,
            'errors' => errors
        });
    }
}`
    };

    displayCodeComparison(beforeAfterExample);
}

function displayCodeComparison(example) {
    const comparisonContainer = document.getElementById('code-comparison');
    if (!comparisonContainer) return;

    const html = `
        <div class="comparison-container">
            <div class="comparison-side before">
                <h4><i class="fas fa-times-circle"></i> Before - Manual Development</h4>
                <div class="comparison-stats">
                    <span class="stat error">⏱️ 4-6 hours</span>
                    <span class="stat error">🐛 Error prone</span>
                    <span class="stat error">📚 Requires expertise</span>
                </div>
                <pre><code class="language-apex">${escapeHtml(example.before)}</code></pre>
            </div>
            
            <div class="comparison-divider">
                <div class="divider-icon">
                    <i class="fas fa-arrow-right"></i>
                </div>
            </div>
            
            <div class="comparison-side after">
                <h4><i class="fas fa-check-circle"></i> After - AI Generated</h4>
                <div class="comparison-stats">
                    <span class="stat success">⚡ 30 seconds</span>
                    <span class="stat success">✅ Best practices</span>
                    <span class="stat success">🚀 Production ready</span>
                </div>
                <pre><code class="language-apex">${escapeHtml(example.after)}</code></pre>
            </div>
        </div>
    `;

    comparisonContainer.innerHTML = html;
    
    if (typeof hljs !== 'undefined') {
        hljs.highlightAll();
    }
}

// Interactive terminal
function initInteractiveTerminal() {
    const terminal = document.getElementById('interactive-terminal');
    if (!terminal) return;

    const commands = [
        { command: 'isc-connect --version', output: 'ISC-CodeConnect v2.1.0' },
        { command: 'isc-connect init salesforce-project', output: '✓ Project initialized with Salesforce templates' },
        { command: 'isc-connect generate apex "Account manager class"', output: '🤖 Generating Apex class...\n✓ AccountManager.cls created\n✓ Test class generated\n✓ Documentation updated' },
        { command: 'isc-connect deploy --env staging', output: '🚀 Deploying to staging...\n✓ Code validated\n✓ Tests passed (98% coverage)\n✓ Deployment successful' }
    ];

    let currentCommand = 0;
    const terminalContent = document.getElementById('terminal-content');

    function executeNextCommand() {
        if (currentCommand >= commands.length) {
            currentCommand = 0;
            terminalContent.innerHTML = '';
        }

        const cmd = commands[currentCommand];
        
        // Add command line
        const commandLine = document.createElement('div');
        commandLine.className = 'terminal-line';
        commandLine.innerHTML = `
            <span class="terminal-prompt">$ </span>
            <span class="terminal-command">${cmd.command}</span>
        `;
        terminalContent.appendChild(commandLine);

        // Type the command
        typeCommand(commandLine.querySelector('.terminal-command'), cmd.command, () => {
            // Add output after a delay
            setTimeout(() => {
                const outputLines = cmd.output.split('\n');
                outputLines.forEach((line, index) => {
                    setTimeout(() => {
                        const outputElement = document.createElement('div');
                        outputElement.className = `terminal-output ${line.includes('✓') ? 'success' : ''}`;
                        outputElement.textContent = line;
                        terminalContent.appendChild(outputElement);
                        
                        // Scroll to bottom
                        terminalContent.scrollTop = terminalContent.scrollHeight;
                    }, index * 300);
                });
                
                currentCommand++;
                setTimeout(executeNextCommand, 3000);
            }, 500);
        });
    }

    function typeCommand(element, text, callback) {
        element.textContent = '';
        let i = 0;
        const timer = setInterval(() => {
            element.textContent += text.charAt(i);
            i++;
            if (i >= text.length) {
                clearInterval(timer);
                if (callback) callback();
            }
        }, 50);
    }

    // Start the demo
    setTimeout(executeNextCommand, 1000);
}

// Architecture diagram interactions
function initArchitectureDiagram() {
    const diagramContainer = document.getElementById('architecture-diagram');
    if (!diagramContainer) return;

    const components = diagramContainer.querySelectorAll('.arch-component');
    const infoPanel = document.getElementById('component-info');

    components.forEach(component => {
        component.addEventListener('click', () => {
            // Remove active class from all components
            components.forEach(c => c.classList.remove('active'));
            
            // Add active class to clicked component
            component.classList.add('active');
            
            // Show component information
            const componentData = getComponentInfo(component.dataset.component);
            displayComponentInfo(componentData, infoPanel);
        });

        // Hover effects
        component.addEventListener('mouseenter', () => {
            component.classList.add('hover');
            highlightConnections(component.dataset.component);
        });

        component.addEventListener('mouseleave', () => {
            component.classList.remove('hover');
            clearHighlights();
        });
    });
}

function getComponentInfo(componentId) {
    const componentData = {
        'api-gateway': {
            title: 'API Gateway',
            description: 'Handles all incoming requests and routes them to appropriate services',
            technologies: ['FastAPI', 'Uvicorn', 'Pydantic'],
            features: ['Rate limiting', 'Authentication', 'Request validation', 'Response formatting']
        },
        'ai-agents': {
            title: 'AI Agent System',
            description: 'Intelligent agents powered by IBM WatsonX for code generation and analysis',
            technologies: ['LangChain', 'WatsonX', 'ReAct Framework'],
            features: ['Code generation', 'Code analysis', 'Natural language processing', 'Context awareness']
        },
        'vector-db': {
            title: 'Vector Database',
            description: 'Stores and retrieves code embeddings for similarity search and context',
            technologies: ['Milvus', 'IBM CIO Milvus', 'Embeddings'],
            features: ['Semantic search', 'Code similarity', 'Fast retrieval', 'Scalable storage']
        },
        'salesforce': {
            title: 'Salesforce Integration',
            description: 'Direct integration with Salesforce orgs for deployment and metadata access',
            technologies: ['Salesforce APIs', 'SFDX', 'Metadata API'],
            features: ['Org connectivity', 'Metadata deployment', 'Code validation', 'Test execution']
        }
    };

    return componentData[componentId] || {
        title: 'Unknown Component',
        description: 'Component information not available',
        technologies: [],
        features: []
    };
}

function displayComponentInfo(data, panel) {
    if (!panel) return;

    const html = `
        <div class="component-info-content">
            <h3>${data.title}</h3>
            <p>${data.description}</p>
            
            <div class="component-technologies">
                <h4>Technologies</h4>
                <div class="tech-tags">
                    ${data.technologies.map(tech => `<span class="tech-tag">${tech}</span>`).join('')}
                </div>
            </div>
            
            <div class="component-features">
                <h4>Key Features</h4>
                <ul>
                    ${data.features.map(feature => `<li>${feature}</li>`).join('')}
                </ul>
            </div>
        </div>
    `;

    panel.innerHTML = html;
    panel.classList.add('visible');
}

function highlightConnections(componentId) {
    const connections = document.querySelectorAll(`[data-connection*="${componentId}"]`);
    connections.forEach(conn => conn.classList.add('highlighted'));
}

function clearHighlights() {
    const connections = document.querySelectorAll('.highlighted');
    connections.forEach(conn => conn.classList.remove('highlighted'));
}

// Performance metrics animation
function initPerformanceMetrics() {
    const metricsContainer = document.getElementById('performance-metrics');
    if (!metricsContainer) return;

    const metrics = [
        { label: 'Code Generation Speed', value: 95, unit: '%', description: 'Faster than manual coding' },
        { label: 'Accuracy Rate', value: 98, unit: '%', description: 'Code compilation success' },
        { label: 'Response Time', value: 250, unit: 'ms', description: 'Average API response' },
        { label: 'Test Coverage', value: 92, unit: '%', description: 'Generated test coverage' }
    ];

    displayMetrics(metrics, metricsContainer);
}

function displayMetrics(metrics, container) {
    const html = metrics.map(metric => `
        <div class="metric-card" data-aos="fade-up">
            <div class="metric-circle" data-percentage="${metric.value}">
                <svg class="progress-ring" width="120" height="120">
                    <circle class="progress-ring-circle" cx="60" cy="60" r="50"></circle>
                </svg>
                <div class="metric-value">
                    <span class="metric-number" data-target="${metric.value}">${metric.value}</span>
                    <span class="metric-unit">${metric.unit}</span>
                </div>
            </div>
            <h4>${metric.label}</h4>
            <p>${metric.description}</p>
        </div>
    `).join('');

    container.innerHTML = html;

    // Animate progress rings
    animateProgressRings();
}

function animateProgressRings() {
    const rings = document.querySelectorAll('.progress-ring-circle');
    
    rings.forEach(ring => {
        const card = ring.closest('.metric-card');
        const percentage = parseInt(card.dataset.percentage);
        const circumference = 2 * Math.PI * 50; // radius = 50
        
        ring.style.strokeDasharray = circumference;
        ring.style.strokeDashoffset = circumference;
        
        // Animate on scroll
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const offset = circumference - (percentage / 100) * circumference;
                    ring.style.strokeDashoffset = offset;
                    observer.unobserve(entry.target);
                }
            });
        });
        
        observer.observe(ring);
    });
}

// Feature showcase
function initFeatureShowcase() {
    const showcase = document.getElementById('feature-showcase');
    if (!showcase) return;

    const features = [
        {
            title: 'Natural Language to Code',
            description: 'Transform plain English descriptions into production-ready Salesforce code',
            demo: 'Create a trigger that validates email addresses',
            icon: 'fas fa-comments'
        },
        {
            title: 'Intelligent Code Analysis',
            description: 'Analyze existing code for improvements, security issues, and optimization opportunities',
            demo: 'Analyze AccountTrigger.cls for best practices',
            icon: 'fas fa-search'
        },
        {
            title: 'Automated Testing',
            description: 'Generate comprehensive test classes with high coverage automatically',
            demo: 'Generate tests for ContactController.cls',
            icon: 'fas fa-vial'
        },
        {
            title: 'Documentation Generation',
            description: 'Create detailed documentation for your codebase automatically',
            demo: 'Document the API endpoints and classes',
            icon: 'fas fa-book'
        }
    ];

    displayFeatureShowcase(features, showcase);
}

function displayFeatureShowcase(features, container) {
    const html = features.map((feature, index) => `
        <div class="feature-showcase-item" data-aos="fade-up" data-aos-delay="${index * 100}">
            <div class="feature-icon">
                <i class="${feature.icon}"></i>
            </div>
            <div class="feature-content">
                <h3>${feature.title}</h3>
                <p>${feature.description}</p>
                <div class="feature-demo">
                    <span class="demo-label">Try it:</span>
                    <code>"${feature.demo}"</code>
                </div>
            </div>
        </div>
    `).join('');

    container.innerHTML = html;
}

// Utility functions
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function showDemoError(message) {
    const errorContainer = document.getElementById('demo-error');
    if (errorContainer) {
        errorContainer.textContent = message;
        errorContainer.style.display = 'block';
        setTimeout(() => {
            errorContainer.style.display = 'none';
        }, 5000);
    }
}

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.innerHTML = `
        <i class="fas fa-${type === 'success' ? 'check' : type === 'error' ? 'times' : 'info'}"></i>
        <span>${message}</span>
    `;
    
    document.body.appendChild(toast);
    
    setTimeout(() => {
        toast.classList.add('show');
    }, 100);
    
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => {
            document.body.removeChild(toast);
        }, 300);
    }, 3000);
}
