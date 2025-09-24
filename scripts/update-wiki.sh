#!/bin/bash

# ISC-CodeConnect Wiki Update Script
# This script updates the GitHub Enterprise wiki with the latest documentation

set -e

# Configuration
WIKI_REPO="https://github.ibm.com/BPManagementTools/isc-code-connect-agent.wiki.git"
PROJECT_DIR="/Users/kirtijha/Documents/WatsonX Projects/AI-PE/isc-code-connect-agent"
TEMP_DIR="/tmp/isc-wiki-update"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🚀 Starting ISC-CodeConnect Wiki Update${NC}"

# Clean up any existing temp directory
if [ -d "$TEMP_DIR" ]; then
    echo -e "${YELLOW}Cleaning up existing temp directory...${NC}"
    rm -rf "$TEMP_DIR"
fi

# Clone the wiki repository
echo -e "${YELLOW}📥 Cloning wiki repository...${NC}"
git clone "$WIKI_REPO" "$TEMP_DIR"
cd "$TEMP_DIR"

# Copy and rename wiki files
echo -e "${YELLOW}📝 Copying wiki files...${NC}"

# Define file mappings (source -> destination)
declare -A file_mappings=(
    ["$PROJECT_DIR/wiki-Home.md"]="Home.md"
    ["$PROJECT_DIR/wiki-Getting-Started.md"]="Getting-Started.md"
    ["$PROJECT_DIR/wiki-Agent-System-Overview.md"]="Agent-System-Overview.md"
    ["$PROJECT_DIR/wiki-Architecture-Deep-Dive.md"]="Architecture-Deep-Dive.md"
    ["$PROJECT_DIR/wiki-Development-Guide.md"]="Development-Guide.md"
    ["$PROJECT_DIR/wiki-API-Documentation.md"]="API-Documentation.md"
    ["$PROJECT_DIR/wiki-Vector-Database-Guide.md"]="Vector-Database-Guide.md"
    ["$PROJECT_DIR/wiki-Use-Cases-and-Examples.md"]="Use-Cases-and-Examples.md"
    ["$PROJECT_DIR/wiki-Security-and-Best-Practices.md"]="Security-and-Best-Practices.md"
    ["$PROJECT_DIR/wiki-FAQ-and-Troubleshooting.md"]="FAQ-and-Troubleshooting.md"
    ["$PROJECT_DIR/wiki-Performance-and-Monitoring.md"]="Performance-and-Monitoring.md"
    ["$PROJECT_DIR/wiki-Contributing.md"]="Contributing.md"
    ["$PROJECT_DIR/wiki-Support.md"]="Support.md"
)

# Copy each file
for source_file in "${!file_mappings[@]}"; do
    dest_file="${file_mappings[$source_file]}"
    
    if [ -f "$source_file" ]; then
        echo "  ✅ Copying $dest_file"
        cp "$source_file" "$dest_file"
    else
        echo -e "  ${RED}❌ Warning: $source_file not found${NC}"
    fi
done

# Check if there are any changes
if [ -z "$(git status --porcelain)" ]; then
    echo -e "${GREEN}✅ No changes detected. Wiki is up to date.${NC}"
else
    echo -e "${YELLOW}📤 Committing and pushing changes...${NC}"
    
    # Add all changes
    git add .
    
    # Create commit message with timestamp
    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    COMMIT_MSG="docs: Update wiki documentation - $TIMESTAMP

Updated wiki pages:
$(git diff --cached --name-only | sed 's/^/- /')"
    
    # Commit changes
    git commit -m "$COMMIT_MSG"
    
    # Push to remote
    git push origin master
    
    echo -e "${GREEN}✅ Wiki updated successfully!${NC}"
    echo -e "${GREEN}🌐 View at: https://github.ibm.com/BPManagementTools/isc-code-connect-agent/wiki${NC}"
fi

# Clean up
echo -e "${YELLOW}🧹 Cleaning up...${NC}"
cd ..
rm -rf "$TEMP_DIR"

echo -e "${GREEN}🎉 Wiki update complete!${NC}"
